"""Granularities belong to the support, never to measurement history."""
import unittest
from padding_your_kernel._core.model import Access, Launch, Matrix, Phase
from padding_your_kernel._core.parametric import Granularity
from padding_your_kernel._core.request_geometry import Coefficients
from padding_your_kernel.model import analyze, prepare
from padding_your_kernel.live import profile


class GranularityInputs(unittest.TestCase):
    def test_units_are_reproducible_and_independent(self):
        cfg=dict(preset="MVT",rows=2,width=7,block=1)
        standard=analyze(cfg)
        self.assertEqual(analyze(dict(cfg,sector_bytes=32,line_bytes=128)),standard)
        self.assertEqual(standard["pad"],1)
        alt=analyze(dict(cfg,sector_bytes=24,line_bytes=96))
        self.assertEqual(alt["line_bytes"],96)
        self.assertEqual(analyze(alt["access_input"])["access_proof"],alt["access_proof"])
        self.assertNotEqual(alt["stability"],standard["stability"])
        self.assertEqual(standard, analyze(cfg))

    def test_malformed_sizes_are_rejected_before_device_work(self):
        for sector,line in ((3,96),(0,16),(False,32),(16,0),(12,32),(1,64)):
            with self.assertRaises(ValueError):
                prepare(dict(preset="MVT",sector_bytes=sector,line_bytes=line))
        with self.assertRaises(ValueError):
            prepare(dict(preset="MVT",sector_bytes=24,line_bytes=96),live=True)

    def test_profile_worker_receives_the_same_choice(self):
        cfg=dict(preset="MVT",rows=2,width=7,block=1)
        called=[]
        def collect(case,params,prior,progress,*,pad):
            called.append(pad)
            return dict(status="unavailable",message="offline")
        report=profile(cfg,collector=collect)
        self.assertEqual(called,[1])
        self.assertEqual(report["pad"],analyze(cfg)["pad"])

    def test_mixed_projections_agree_with_coordinate_unions(self):
        # The catalogue uses compressed formulas for two intersecting read streams.
        # Small equivalent grids let the generic projection enumerate each union.
        square = Matrix("A", 32, 32, base=12)
        wide = Matrix("A", 4, 64, base=12)
        for m, block, grid, second, shared in (
            (square, (8, 4), (4, 8), ("x", "t"), ("y", "t")),
            (wide, (16, 1), (4, 1), ("t", "x"), ("t", 0)),
        ):
            domain = (0, m.width, 0, grid[1] * block[1])
            ops = (Access(m, "ld", *second), Access(m, "ld", *shared))
            launch = Launch(block, grid, domain, (Phase(m.rows, ops),))
            for units in (Granularity(4,4),Granularity(16,64),Granularity(24,96)):
                actual = Coefficients.rectangular(launch,m,units).table(17)
                for pad in range(18):
                    visits={}
                    totals=[0]*6
                    for x in range(grid[0]):
                        for y in range(grid[1]):
                            for w in range(launch.warps):
                                for step in launch.steps((x,y),w):
                                    for op in step:
                                        totals[0]+=len(op.touched(pad,units.sector_bytes))
                                        totals[4]+=len(op.touched(pad,units.line_bytes))
                                        for i,tag in enumerate(op.units(pad,units.sector_bytes)):
                                            if tag is not None:
                                                visits.setdefault((x,y,w,i),set()).add(tag)
                    totals[2]=sum(map(len,visits.values()))
                    self.assertEqual(tuple(totals),actual[pad])
