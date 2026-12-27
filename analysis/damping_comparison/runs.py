"""The runs compared: three damping settings on the full and the short fault at six normal stresses, plus the 0.5 mm mesh."""
SIGMAS = (2, 3, 4, 6, 7, 8)
DAMPINGS = ("none", "solid", "solid + boundary")
FIRST = {("long", "none"): 434, ("short", "none"): 454, ("long", "solid"): 460, ("short", "solid"): 466,
         ("long", "solid + boundary"): 472, ("short", "solid + boundary"): 478}
RUN_LIST = [dict(run=f"TS{n + i:04d}", fault=f, damping=d, sigma_n=float(s), mesh_mm=1.0)
            for (f, d), n in FIRST.items() for i, s in enumerate(SIGMAS)]
RUN_LIST += [dict(run=r, fault="long", damping="none", sigma_n=s, mesh_mm=0.5)
             for r, s in (("TS0451", 2.0), ("TS0452", 6.0), ("TS0453", 8.0))]
