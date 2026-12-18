"""Offline checks of cache and virtual translation projections on scalar inputs."""
from collections import Counter
from itertools import permutations
import json
import unittest

from padding_your_kernel._core.cache_mapping import (
    CacheMap, RTX4060TI, access_mapping, masked_mapping, placement,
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
        # Check the calibrated relative map without assuming an absolute group ID.
        self.assertEqual(RTX4060TI.key(256*128),(0,0x15))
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
