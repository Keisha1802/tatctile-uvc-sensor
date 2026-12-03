import gmsh, json, sys, numpy as np, math
gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
gmsh.option.setNumber("Geometry.OCCImportLabels", 1)
gmsh.model.occ.importShapes(sys.argv[1]); gmsh.model.occ.synchronize()
gmsh.option.setNumber("Mesh.MeshSizeMin", 2.5); gmsh.option.setNumber("Mesh.MeshSizeMax", 8.0)
gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 6)
gmsh.option.setNumber("Mesh.Algorithm", 1)
vols = gmsh.model.getEntities(3)
keep = {}
for d, t in vols:
    bb = gmsh.model.getBoundingBox(d, t)
    if math.dist(bb[:3], bb[3:]) >= 4.0:
        keep[t] = dict(name=gmsh.model.getEntityName(d, t), bb=bb)
gmsh.model.mesh.generate(2)
out = {}
for t in keep:
    surfs = gmsh.model.getBoundary([(3, t)], oriented=False, recursive=False)
    tris = []
    for (dd, s) in surfs:
        et, tags, nodes = gmsh.model.mesh.getElements(2, abs(s))
        for e, nd in zip(et, nodes):
            if e == 2:
                tris.append(np.array(nd, np.int64).reshape(-1, 3))
    if tris:
        out[t] = np.vstack(tris)
ntags, coords, _ = gmsh.model.mesh.getNodes()
pos = {int(k): coords[3*i:3*i+3] for i, k in enumerate(ntags)}
allT = sum(len(v) for v in out.values())
print("volumes", len(out), "triangles", allT)
np.save("nodes_tags.npy", np.array(ntags, np.int64)); np.save("nodes_xyz.npy", np.array(coords).reshape(-1, 3))
import pickle; pickle.dump(dict(tris=out, meta=keep), open("mesh.pkl", "wb"))
