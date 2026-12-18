"""Integer certificates and tiny schedule checks. No profiling is performed."""
from fractions import Fraction
from itertools import product
import json
import unittest

from padding_your_kernel._core.scheduler import scheduler_report


def cell(totals, peaks, *, grid=4, h=4, u=12):
    B,J,A,L = totals
    b,j,a,l = peaks
    return dict(active=B, issue=J, warps=A, waiting=L, warps_max=a, waiting_max=l,
                resources=dict(first=grid, total=grid, first_max=1, total_max=1),
                scheduler_peaks=dict(active_max=b, issue_max=j, schedulers_per_sm=h,
                                     max_warps_per_scheduler=u))


def margins(c):
    p = c["scheduler_peaks"]
    return ((c["active"], c["issue"], c["warps"], c["waiting"]),
            (p["active_max"], p["issue_max"], c["warps_max"], c["waiting_max"]))


def uniform_pair():
    # Same margins for each of the 16 schedulers. Both traces require
    # eight warps per scheduler if their assignment is fixed.
    def repeated(values):
        return cell(tuple(16*v for v in values), values)
    return repeated((100,5,770,530)), repeated((115,5,900,540))


class SchedulerTests(unittest.TestCase):
    def check_rows(self, raw, rows, u, long_on_issue):
        # Put long_on_issue long and (u-long_on_issue) other states on
        # every issue cycle. At least one other state is required.
        self.assertTrue(0 <= long_on_issue < u)
        sums, peaks = margins(raw)
        for values,total,peak in zip(zip(*rows),sums,peaks):
            self.assertEqual((sum(values), max(values)), (total, peak))
        measured = []
        for b,j,a,l in rows:
            le, ne, e = l-j*long_on_issue, a-l-j*(u-long_on_issue), b-j
            self.assertTrue(j>0 and min(le,ne)>=0 and 0 < e <= le+ne <= u*e)
            measured.append((e,le,ne))
        return measured

    def test_average_bounds_and_integer_counterexamples(self):
        observed = uniform_pair()
        report = scheduler_report(*observed, grid=4, warps_per_block=32, fixed=True)
        self.assertEqual(report, json.loads(json.dumps(report)))
        for mode,u,g4,margin in (("device",12,90,Fraction(1,11)),
                                 ("fixed",8,260,Fraction(63,209))):
            r = report[mode]
            self.assertEqual(r["counts"]["E"]["increase"],16)
            self.assertEqual(r["counts"]["NE"]["increase"],16)
            self.assertEqual(r["compared"]["long_at_least"][4],g4)
            bound = r["composition"]["other_up_long_down"]
            self.assertEqual(bound["count"],16)
            self.assertEqual(Fraction(*bound["majority_gap"]),margin)
            w = r["witnesses"]
            self.assertEqual(w["opposite_signs"],["W","LE"])
            for t in ("LE","W"):
                self.assertEqual(w["attained_delta"][t], r["delta"][t])
            for side, raw in zip(("baseline","compared"),observed):
                certificate = w[side]
                self.assertTrue(certificate["mixed_or_separate"])
                rows = [row for n,*row in certificate["rows"] for i in range(n)]
                self.assertEqual(len(rows),16)
                high = self.check_rows(raw,rows,u,0)
                low = self.check_rows(raw,rows,u,u-1)
                self.assertEqual([sum(le for _,le,_ in trace) for trace in (low,high)],
                                 certificate["LE"])
                separate = 0
                for e,l,n in high:
                    # With identical per-SMSP margins we can place at least
                    # one warp of each state on each cycle, or segregate them.
                    self.assertTrue(n>=e and l>=e)
                    only_long = e-(n+u-1)//u
                    self.assertTrue(only_long<=l<=only_long*u)
                    separate += only_long
                self.assertEqual(certificate["W"],[0,separate])

    def test_mean_guarantee_charges_one_deficit_once(self):
        a,b = uniform_pair()
        # Candidate A has 45 missing warp cycles relative to its maximum.
        # The budget permits at most floor((45/110)/(1/11)) = 4 failures.
        b["warps"] -= 45
        d = scheduler_report(a,b,grid=4,warps_per_block=32)["device"]
        bound = d["composition"]["other_up_long_down"]
        self.assertEqual(Fraction(*bound["loss"]),Fraction(45,110))
        self.assertEqual(bound["count"],12)

    def test_joint_bound_beats_separate_intersection(self):
        # Three scheduler pairs increase both E and LE. The fourth is
        # unchanged. These explicit assignments attain the lower bound.
        base, raised = (10,1,20,15), (12,1,24,21)
        left, right = [base]*4, [base]+[raised]*3
        def aggregate(rows):
            return cell(tuple(map(sum,zip(*rows))),tuple(map(max,zip(*rows))),
                        grid=1,h=4,u=2)
        x,y = aggregate(left), aggregate(right)
        r = scheduler_report(x,y,grid=1,warps_per_block=8,fixed=True)["fixed"]
        self.assertEqual([r["counts"][m]["increase"] for m in ("E","LE")],[3,3])
        self.assertEqual(r["joint"]["E_LE"]["increase"],3)
        a,b = self.check_rows(x,left,2,0), self.check_rows(y,right,2,0)
        self.assertEqual(sum(e1>e0 and l1>l0 for (e0,l0,_),(e1,l1,_) in zip(a,b)),3)

    def test_direction_symmetry_and_missing_records(self):
        x, y = uniform_pair()
        r = scheduler_report(y,x,grid=4,warps_per_block=32)
        self.assertNotIn("fixed",r)
        self.assertEqual(r["device"]["composition"]["other_down_long_up"]["count"],16)
        self.assertEqual(r["device"]["counts"]["NE"]["decrease"],16)
        x.pop("warps_max")
        d = scheduler_report(x,y,grid=4,warps_per_block=32)
        self.assertEqual(d["reason"],"missing_warp_peaks")
        self.assertEqual(d["device"]["composition"]["other_up_long_down"]["count"],0)
        self.assertEqual(d["device"]["counts"]["E"]["increase"],16)
        self.assertIsNone(d["device"]["witnesses"]["baseline"])
        x.pop("scheduler_peaks")
        self.assertFalse(scheduler_report(x,y,grid=4,warps_per_block=32)["available"])

    def test_contradictions_and_zero_empty(self):
        x,y = uniform_pair()
        for patch in (dict(warps_max=True),dict(waiting_max=0),dict(issue=x["issue"]+1),
                      dict(resources=dict(x["resources"],total=5))):
            with self.assertRaises(ValueError):
                scheduler_report(dict(x,**patch),y,grid=4,warps_per_block=32)
        c = cell((5,5,5,0),(5,5,5,0),grid=1,h=1,u=1)
        r = scheduler_report(c,c,grid=1,warps_per_block=1)["device"]
        self.assertEqual(r["composition"]["other_up_long_down"]["reason"],"possibly_zero_empty")
        bad = scheduler_report(x,y,grid=4,warps_per_block=4,fixed=True)
        self.assertIn("device",bad)
        self.assertIn("fixed_exclusion",bad)
        self.assertNotIn("fixed",bad)

    def test_large_grid_is_not_a_scheduler_count(self):
        g = 2**30
        c = cell((4*g,2*g,8*g,2*g),(g,g//2,2*g,g//2),grid=g,h=2,u=3)
        c["resources"].update(first_max=g//2,total_max=g//2)
        def report(c):
            return scheduler_report(c,c,grid=g,warps_per_block=1,fixed=True)
        partial = report(c)
        self.assertEqual(partial["subset_limit"]["sizes"],[1,2*g])
        self.assertIsNone(partial["device"]["witnesses"]["baseline"])
        c["sm_count"] = 2
        complete = report(c)
        self.assertNotIn("subset_limit",complete)
        self.assertEqual(complete["device"]["K"],4)
        # Many CTAs may use this SMSP. The per-CTA upper bound of 1 does
        # not apply even if warp placement is fixed.
        self.assertEqual(complete["fixed"]["baseline"]["u"],3)
        self.assertEqual(complete["fixed"]["baseline"]["r"],2)
        with self.assertRaises(ValueError):
            report(dict(c,sm_count=1))

    def test_one_scheduler_witnesses_by_enumeration(self):
        # Enumerate all active/long counts in two empty cycles and one
        # issue cycle. Check the emitted constructive claims independently.
        for u in (1,2,3):
            empty = [(a,l) for a in range(1,u+1) for l in range(a+1)]
            issue = [(a,l) for a,l in empty if a>l]
            cases = {}
            for (a,l),(b,m),(d,n) in product(issue,empty,empty):
                summary = (3,1,a+b+d,l+m+n)
                # E=2. The all-mixed and completely separated schedules
                # must have the same total activity and LE on empty cycles.
                cases.setdefault(summary,set()).add(((m==b)+(n==d),m+n,b+d,
                                                       int(0<m<b)+int(0<n<d)))
            for summary, traces in cases.items():
                c = cell(summary,summary,grid=1,h=1,u=u)
                r = scheduler_report(c,c,grid=1,warps_per_block=u)["device"]
                for k,metric in enumerate(("W","LE")):
                    lo,hi = r["baseline"]["totals"][metric]
                    self.assertTrue(all(lo<=t[k]<=hi for t in traces))
                w = r["witnesses"]["baseline"]
                if w:
                    for k,metric in enumerate(("W","LE")):
                        self.assertLessEqual(set(w[metric]),{t[k] for t in traces})
                    if w["mixed_or_separate"]:
                        self.assertEqual({v for _,l,a,v in traces
                                          if (l,a)==(summary[3],summary[2]-u)} & {0,2}, {0,2})

    def test_missing_peak_cannot_be_assumed_attained(self):
        x,y = uniform_pair()
        all_peaks = scheduler_report(x,y,grid=4,warps_per_block=32,fixed=True)
        for name in ("warps_max","waiting_max"):
            c = dict(x)
            del c[name]
            r = scheduler_report(c,y,grid=4,warps_per_block=32,fixed=True)
            for mode in ("device","fixed"):
                self.assertIsNone(r[mode]["witnesses"]["baseline"])
                self.assertEqual(r[mode]["composition"]["other_up_long_down"]["count"],0)
                for label,bounds in all_peaks[mode]["delta"].items():
                    lo,hi = r[mode]["delta"][label]
                    self.assertTrue(lo<=bounds[0]<=bounds[1]<=hi)

    def test_small_warp_schedules_and_arbitrary_matches(self):
        # Exhaust an alphabet of one- or two-cycle empty runs and two
        # simultaneous SMSPs. One issue per scheduler always occupies one
        # non-long slot; the two schedules need not have the same duration.
        states = [(e,l,a-l) for e in (1,2) for a in (1,2) for l in range(a+1)]
        def pack(rows):
            traces = [(e+1,1,1+e*(l+n),e*l) for e,l,n in rows]
            c = cell(tuple(map(sum,zip(*traces))),tuple(map(max,zip(*traces))),
                     grid=1,h=2,u=3)
            return c,[dict(E=e,LE=e*l,NE=e*n,W=e*(n==0)) for e,l,n in rows]

        for x,y in product(states,repeat=2):
            base, left = pack((x,states[-1]))
            other, right = pack((y,states[0]))
            pair = scheduler_report(base,other,grid=1,warps_per_block=4,fixed=True)
            for mode in ("device","fixed"):
                r = pair[mode]
                for t,delta in r["delta"].items():
                    if t == "one_active_empty":
                        continue
                    diff = sum(b[t]-a[t] for a,b in zip(left,right))
                    self.assertTrue(delta[0] <= diff <= delta[1])
                for order in (right,right[::-1]):
                    for key,sign in (("increase",1),("decrease",-1)):
                        for metric,bound in {**r["counts"],**r["joint"]}.items():
                            matched = sum(all(sign*(b[t]-a[t])>0 for t in metric.split("_"))
                                          for a,b in zip(left,order))
                            self.assertLessEqual(bound[key],matched)
                    actual = sum(a["LE"]*b["E"]>b["LE"]*a["E"]
                                 and a["NE"]*b["E"]<b["NE"]*a["E"] for a,b in zip(left,order))
                    self.assertLessEqual(r["composition"]["other_up_long_down"]["count"],actual)
                for index,lower in enumerate(r["compared"]["long_at_least"]):
                    self.assertLessEqual(lower,sum(t["E"] for t in right if t["LE"]>index*t["E"]))
