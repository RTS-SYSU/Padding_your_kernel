"""Offline checks of cache and virtual translation projections on scalar inputs."""
from collections import Counter
from itertools import permutations
import json
import unittest

from padding_your_kernel._core.cache_mapping import (
    CacheMap, access_mapping, masked_mapping, placement,
)
from padding_your_kernel._core.geometry import rectangular
from padding_your_kernel._core.model import Access, Launch, Matrix, Phase
from padding_your_kernel._core.parametric import WarpOp
from padding_your_kernel._core.translation import (
    masked_translation, translation_predecessors, translation_report,
)


def expanded(launch, m):
    """Build actual per-CTA steps without run compression or block merging."""
    for cy in range(launch.grid[1]):
        for cx in range(launch.grid[0]):
            block = []
            for phase in launch.phases:
                for t in range(phase.count):
                    step = []
                    for op in phase.ops:
                        if op.matrix != m:
                            continue
                        for w in range(launch.warps):
                            coords = tuple(op.point(*p, t) if p else None
                                           for p in launch.lanes((cx,cy), w))
                            step.append((w, WarpOp(m,op.kind,coords)))
                    block.append(step)
            yield block


class StaticLayersTests(unittest.TestCase):
    def test_unordered_group_pressure_ignores_permutations_and_step_boundaries(self):
        m = Matrix("X", 3, 39)
        launch = Launch((3,1),(1,1),(0,3,0,1),(Phase(39,(Access(m,"ld","x","t"),)),))
        kwargs = dict(mapping=CacheMap(1,2,line_bytes=64), slice_capacity=1, by_request=True)
        expected = access_mapping(launch,"X",1,**kwargs)
        flat = [req for step in next(expanded(launch,m)) for req in step]
        for steps in ([flat], [[r] for r in reversed(flat)], [flat[::2],flat[1::2]]):
            got = masked_mapping(m,1,[steps],**kwargs)
            self.assertEqual(got["joint_reuse"],expected["joint_reuse"])
            self.assertEqual(got["equal_size_changes"],expected["equal_size_changes"])
            self.assertNotIn("adjacent_changes",got)
            joint = got["joint_reuse"]
            self.assertEqual(joint["cuts"],1)
            self.assertFalse(joint["simultaneous_required"])
            self.assertFalse(joint["order_required"])
            for side,pad,hist in zip(("baseline","candidate"),(0,1),joint["cta_group_histogram"]):
                counts = Counter(z for _,op in flat for z in op.touched(pad,32))
                used = {z // 2 for z in counts}
                repeat = {z for z,n in counts.items() if n>1}
                self.assertEqual(hist,[(len(used),sum(counts.values())-len(counts))])
                self.assertEqual(joint[side]["reuse_sectors"],len(repeat))
                self.assertEqual(joint[side]["joint_unplaced"],len({z//2 for z in repeat})-1)
                self.assertEqual(got[side]["positions"],len(flat))

    def test_unordered_interwarp_repeats_stores_and_singletons(self):
        m = Matrix("A",1,32)
        def op(kind, col):
            return WarpOp(m,kind,((0,col),)+(None,)*31)
        items = [(0,op("ld",0)), (1,op("ld",1)), (1,op("ld",8))]
        for with_write in (True, False):
            rows = items+([(1,op("st",24))] if with_write else [])
            data = masked_mapping(m,1,[[rows]],mapping=CacheMap(4,2,line_bytes=32),by_request=True)
            self.assertEqual(data["baseline"]["repeat_positions"],0)
            self.assertEqual(data["baseline"]["cta_repeat_positions"],1)
            joint = data["joint_reuse"]
            self.assertEqual(joint["positions"]["common"],1)
            self.assertTrue(joint["positions"]["forward"]["holds"])
            self.assertEqual(joint["writes_present"],with_write)
            self.assertEqual(joint["cta_group_histogram"],None if with_write else [[(1,1)],[(1,1)]])

    def test_modulo_tag_deficits_and_peaks_from_byte_addresses(self):
        m = Matrix("X",9,67,base=28)
        phases = (Phase(9,(Access(m,"ld","x","t"),Access(m,"st","x","t",0,24))),
                  Phase(7,(Access(m,"ld","x","t",0,36),)))
        launch = Launch((9,1),(1,1),(0,9,0,1),phases)
        for line_bytes in (32,64,96,128,256):
            for groups,ways in ((1,1),(3,2),(7,4)):
                mapping = CacheMap(groups,ways,line_bytes=line_bytes)
                report = access_mapping(launch,"X",7,mapping=mapping)
                self.assertEqual(report["mapping"]["line_bytes"],line_bytes)
                self.assertEqual(report["mapping"]["xor_masks"],[])
                if ways == 1:
                    self.assertEqual(report["position_thresholds"],[2])
                for key,pad in (("baseline",0),("candidate",7)):
                    side = report[key]
                    for kind,cols in (("ld",[*range(9),*range(36,43)]),("st",range(24,33))):
                        peak = pair_peak = deficit = 0
                        previous = set()
                        repeats_by_line = Counter()
                        seen = set()
                        for col in cols:
                            addresses = [m.base+4*(r*(m.width+pad)+col) for r in range(m.rows)]
                            lines = {a//line_bytes for a in addresses}
                            sectors = {a//32 for a in addresses}
                            for sector in sectors:
                                repeats_by_line[sector*32//line_bytes] += int(sector in seen)
                            seen.update(sectors)
                            peak = max(peak,len(lines))
                            pair_peak = max(pair_peak,len(lines|previous))
                            previous = lines
                            counts = Counter(line%groups for line in lines)
                            deficit += sum(max(0,n-ways) for n in counts.values())
                        scope = side if kind=="ld" else side["stores"]
                        self.assertEqual(scope["peak_bytes"],peak*line_bytes)
                        self.assertEqual(scope["tag_deficit_sum"],[deficit,deficit])
                        if kind=="ld":
                            self.assertEqual(side["adjacent"]["peak_bytes"],pair_peak*line_bytes)
                            sizes = Counter(line%groups for line in repeats_by_line)
                            upper = [sum(n for line,n in repeats_by_line.items()
                                         if sizes[line%groups]>=t) for t in report["position_thresholds"]]
                            for field in ("position_upper","block_position_upper","cta_position_upper"):
                                self.assertEqual(side[field],upper)

    def test_direct_mapped_non_power_of_two_line_and_window(self):
        m = Matrix("A",2,48)
        launch = Launch((2,1),(1,1),(0,2,0,1),(Phase(1,(Access(m,"ld","x",0),)),))
        mapping = CacheMap(groups=2,ways=1,line_bytes=96,window_bytes=960)
        self.assertEqual(mapping.key(959),(0,1))
        self.assertEqual(mapping.key(960),(1,0))
        self.assertEqual(placement([0,95,96,192],mapping)["tag_deficit"],[1,1])
        p = access_mapping(launch,"A",24,mapping=mapping)
        example = p["equal_size_examples"]["smaller"]["baseline"]["local_overflow"]
        self.assertEqual(example["line_addresses"],[0,192])
        self.assertEqual(p["candidate"]["tag_deficit_sum"],[0,0])

    def test_overlapping_intervals_cover_more_than_four_sectors_per_tag(self):
        m = Matrix("A",1,128)
        op = WarpOp(m,"ld",tuple((0,8*i) for i in range(16)))
        blocks = [[[(0,op)]]*3]
        # The first cut has 16 live sectors. A direct-mapped set can
        # protect 8, 3 or 1, depending on line size. Only the serial
        # path certifies a second independent cut.
        overlapped = ((0,1,None),(1,4,None),(2,3,None),(None,None,None),(None,None,None))
        serial = ((0,1,None),(1,2,None),(2,3,None),(None,None,None))
        for line_bytes in (32,96,256):
            for slots,cuts in ((overlapped,1),(serial,2)):
                p = masked_mapping(m,1,blocks,mapping=CacheMap(1,1,line_bytes=line_bytes),
                                   paths={(0,0):slots})
                self.assertEqual(p["baseline"]["cut_lower"],cuts*(16-line_bytes//32))
                self.assertEqual(p["baseline"]["certified_repeats"],cuts*16)

    def test_line_and_mask_validation(self):
        self.assertEqual(CacheMap(2,3,1024).line_bytes,128)
        for size in (0,-32,True,8,63,96.0):
            with self.assertRaises(ValueError):
                CacheMap(2,1,line_bytes=size)
        with self.assertRaises(ValueError):
            CacheMap(2,1,line_bytes=96,window_bytes=128)
        with self.assertRaises(ValueError):
            CacheMap(4,2,xor_masks=(4,))
        with self.assertRaises(TypeError):
            placement([0,1])

    def test_rectangular_and_explicit_masked_projections(self):
        for size in (1,2,4,8):
            m = Matrix("T",20,20,element_bytes=size,base=3*size)
            aux = Matrix("V",20,20)
            phases = (Phase(12,(Access(m,"ld","x","t"), Access(aux,"ld","x",0),
                                Access(m,"st","t","x"), Access(m,"ld","y","x"))),
                      Phase(2,()), Phase(7,(Access(m,"ld","t","y"),)))
            launch = Launch((8,8),(3,2),(1,13,1,13),phases)
            blocks = list(expanded(launch,m))
            mapping = CacheMap(4,2,xor_masks=(3,2))
            r = access_mapping(launch,"T",5,mapping=mapping)
            self.assertEqual(r, masked_mapping(m,5,blocks,mapping=mapping))
            for key in ("baseline","candidate"):
                flow = rectangular(launch,"T",5)["flows"]["ld"]["32"][key]
                side = r[key]
                self.assertEqual(side["repeat_positions"],flow["within_warp"])
                self.assertEqual(side["cta_first_positions"],flow["unique"]+flow["across_blocks"])
                self.assertEqual(side["cta_repeat_positions"]+side["cta_first_positions"],flow["touches"])
                # Count distinct line tags directly at each logical step.
                deficits = 0
                for block in blocks:
                    for step in block:
                        tags = {line for _,op in step if op.kind=="ld"
                                for line in op.touched(5 if key=="candidate" else 0,128)}
                        counts = Counter(mapping.key(128*line) for line in tags)
                        deficits += sum(max(0,n-mapping.ways) for n in counts.values())
                self.assertEqual(side["tag_deficit_sum"],[deficits,deficits])
            for window in (13,64):
                args = dict(conditions=dict(window_bytes=window,order="warp",capacity=6,
                                            interference=0,initial_hits=0), baseline_pad=2)
                t = translation_report(launch,"T",5,**args)
                self.assertEqual(t, masked_translation(m,5,blocks,**args))
                self.assertEqual(t, json.loads(json.dumps(t)))
                for side,pad in [("baseline",2),("candidate",5)]:
                    # Check every byte, including scalars crossing a window.
                    windows = {(m.base+(r*(m.width+pad)+c)*size+j)//window
                               for block in blocks for step in block for _,op in step
                               if op.kind=="ld" for p in op.coords if p is not None
                               for r,c in (p,) for j in range(size)}
                    self.assertEqual(t[side]["P_K"],len(windows))
                    self.assertEqual(t[side]["cta_misses"][2],[0,0])

    def test_equal_footprint_identifies_different_group_pressure(self):
        m = Matrix("A",4,64)
        launch = Launch((4,1),(1,1),(0,4,0,1),(Phase(1,(Access(m,"ld","x",0),)),))
        p = access_mapping(launch,"A",32,mapping=CacheMap(2,2))
        self.assertEqual(p["baseline"]["peak_bytes"],p["candidate"]["peak_bytes"])
        self.assertEqual(p["baseline"]["tag_deficit_sum"],[2,2])
        self.assertEqual(p["candidate"]["tag_deficit_sum"],[0,0])
        self.assertEqual(p["equal_size_changes"]["smaller"],1)
        self.assertEqual(p["equal_size_examples"]["smaller"]["baseline"]["local_overflow"]["lines"],4)
        self.assertIsNone(p["baseline"]["cut_lower"])
        self.assertIsNone(access_mapping(launch,"A",32)["deficit_changes"])

    def test_permutation_unknown_between_windows(self):
        a, b = (3,1,1,0), (2,1,1,0)
        addresses = [128*(16*w+g+4*i) for w,counts in enumerate((a,b))
                     for g,n in enumerate(counts) for i in range(n)]
        result = placement(addresses,CacheMap(4,2,window_bytes=128*16),slice_capacity=1)
        possible = [sum(max(0,x+y-2) for x,y in zip(a,p)) for p in permutations(b)]
        self.assertEqual(result["tag_deficit"],[min(possible),max(possible)])
        self.assertIsNone(result["joint_deficit"])

    def test_reuse_requires_a_complete_instruction_path(self):
        m = Matrix("A",4,33)
        op = WarpOp(m,"ld",((0,0),(1,0),(2,0),None,(0,0)))
        blocks = [[[(0,op),(1,op)],[],[(0,op)],[(1,op)]]]
        slots = ((0,1,None),(None,None,None),(1,3,None),(None,None,None))
        p = masked_mapping(m,7,blocks,mapping=CacheMap(1,2),paths={(0,0):slots})
        self.assertEqual((p["read_warps"],p["verified_warps"]),(2,1))
        self.assertFalse(p["ordered_reads"])
        self.assertEqual(p["baseline"]["certified_repeats"],3)
        self.assertEqual(p["baseline"]["cut_lower"],1)
        self.assertEqual(p["baseline"]["cta_first_positions"],3)
        self.assertEqual(p["baseline"]["first_positions"],6)
        with self.assertRaises(ValueError):
            masked_mapping(m,7,blocks,paths={(0,1):slots[:2]})
        launch = Launch((3,1),(1,1),(0,3,0,1),(Phase(2,(Access(m,"ld","x",0),)),))
        r = access_mapping(launch,"A",7,mapping=CacheMap(1,2),slots=slots)
        self.assertTrue(r["ordered_reads"])
        self.assertEqual(r["baseline"]["cut_lower"],1)

    def test_translation_counts_need_assumptions(self):
        m = Matrix("A",1,3)
        launch = Launch((1,1),(1,1),(0,1,0,1),
                        (Phase(1000,tuple(Access(m,"ld",0,i) for i in range(3))),))

        def result(**kw):
            return translation_report(launch,"A",1,conditions=dict(window_bytes=4,**kw))["baseline"]

        self.assertIsNone(result()["misses"])
        self.assertEqual(result()["P_I"],3000)
        self.assertEqual(result(capacity=2,initial_hits=0)["misses"],[3,3000])
        ordered = dict(initial_hits=0,order="warp",interference=0)
        self.assertEqual(result(capacity=2,**ordered)["misses"],[3000,3000])
        self.assertEqual(result(capacity=3,external_windows=0,**ordered)["misses"],[3,3])
        self.assertEqual(result(capacity=3,external_windows=0)["misses"],[0,3])
        with self.assertRaises(ValueError):
            result(capacity=2,interference=0)

    def test_other_warp_can_refresh_shared_window(self):
        m = Matrix("A",1,3)

        def event(w,i):
            return w,WarpOp(m,"ld",(None,(0,i),(0,i)))

        steps = [[event(0,i)] for i in (0,1,2,0)]
        cfg = dict(order="warp",capacity=2,initial_hits=0,window_bytes=4)
        alone = masked_translation(m,0,[steps],conditions=cfg)["baseline"]
        self.assertEqual(alone["misses"],[4,4])
        steps.append([event(1,0)])
        shared = masked_translation(m,0,[steps],conditions=cfg)["baseline"]
        self.assertEqual(shared["misses"],[3,5])
        self.assertEqual(shared["gamma"],2)

    def test_partial_order_and_unobserved_lookups(self):
        before = [(0,1),(1,2),(2,3)]
        r = translation_predecessors([0,1,2,0],before,capacity=2,initial_hits=0)
        self.assertEqual(r[3]["status"],"miss")
        r = translation_predecessors([0,1,2,0],before,capacity=3,initial_hits=0)
        self.assertEqual(r[3]["status"],"unknown")
        r = translation_predecessors([0,1,2,0],before,capacity=3,initial_hits=0,external_windows=0)
        self.assertEqual(r[3]["status"],"hit")
        with self.assertRaises(ValueError):
            translation_predecessors([3,3],[(0,1),(1,0)],capacity=1)

    def test_writes_do_not_create_target_read_lookups(self):
        m = Matrix("W",1,6)
        block = [[(0,WarpOp(m,"ld",(None,))), (0,WarpOp(m,"st",((0,0),)))]]
        r = masked_translation(m,0,[block],conditions=dict(window_bytes=4096))
        self.assertFalse(r["applicable"])
        self.assertEqual(r["reason"],"no_target_read")
        p = masked_mapping(m,1,[block],mapping=CacheMap(1,2))
        self.assertEqual(p["baseline"]["stores"]["positions"],1)
        self.assertEqual(p["baseline"]["positions"],0)
        self.assertIsNone(p["baseline"]["cut_lower"])
