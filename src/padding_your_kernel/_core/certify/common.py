"""Certificates when all candidate layouts share one family of windows."""
from ..grouping import _ctas


def _hulls(launch,m,q):
    """Enclose target addresses in a row interval per active CTA row.

    Only a superset is needed to prove implication of line equality. A
    failed test on that superset is NOT an actual counterexample.
    """
    read = [(op,p.count) for p in launch.phases for op in p.ops if op.kind=="ld" and op.matrix==m]
    if not read:
        return
    bx,by=launch.block
    x0,x1,y0,y1=launch.domain
    for (x,y),_ in _ctas(launch,{op for op,_ in read},q):
        intervals = {}
        for op,n in read:
            a,b = op.point(max(x*bx,x0),max(y*by,y0),0)
            c,d = op.point(min((x+1)*bx,x1)-1,min((y+1)*by,y1)-1,n-1)
            for r in range(a,c+1):
                first,last=intervals.get(r,(b,d))
                intervals[r] = min(first,b),max(last,d)
        yield sorted((r,first,last) for r,(first,last) in intervals.items())


def refinement(launch,m,ref,pads,line):
    """Certify, per CTA: same candidate line implies same reference line.

    The result contains the candidates with a proof. Addresses are ordered
    lexicographically. Within a row two different phases cannot have an
    internal break at the same point. Between consecutive rows examine the
    single pair of endpoint addresses, not the unused gap.
    """
    if launch.matrices.get(m.name)!=m:
        raise ValueError("target missing")
    q = m.words_per_unit(line)
    b = m.base//m.element_bytes
    pitch = m.width+ref
    supported = set(pads)
    for hull in _hulls(launch,m,q):
        prev=None
        for r,x,y in hull:
            first,last = b+r*pitch+x,b+r*pitch+y
            if first//q!=last//q:
                supported = {p for p in supported if r*(p-ref)%q==0}
            if prev is not None and prev[1]//q!=first//q:
                s,old=prev
                if first-old-(r-s)*ref < q:
                    supported = {p for p in supported
                                 if (old+s*(p-ref))//q != (first+r*(p-ref))//q}
            prev=r,last
            if not supported:
                return frozenset()
    return frozenset(supported)
