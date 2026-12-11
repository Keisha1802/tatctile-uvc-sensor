# STEP -> twin mesh (host/dg6_mesh.npz)

Regenerate after a CAD change (needs `pip install gmsh fast-simplification`, run in this folder):

    python3 mesh.py /path/DG6_V6.step      # tessellate (mesh.pkl, nodes_*.npy)
    python3 build.py                       # group finger 1 triangles per moving link + palm (groups.pkl)
    python3 decim2.py                      # decimate -> ../../host/dg6_mesh.npz

The joint points / link lengths are in host/hand_model.py (measured from the same STEP file).
