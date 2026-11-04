using System;
using System.Collections.Generic;
using UnityEngine;

[Serializable] public class OsmShape { public float[] p; public float h; public float w; public string name; public string kind; public float min; }
[Serializable] public class LocationData
{
    public string id, name, city, credit; public float lat, lon; public string[] clues;
    public OsmShape[] buildings, roads, parks, water;
    public static LocationData Load(string id) => JsonUtility.FromJson<LocationData>(Resources.Load<TextAsset>("Locations/" + id).text);
}
[Serializable] public class LocationIndex { public string[] ids; }

/// Builds a walkable 3D neighbourhood from baked OpenStreetMap data at runtime:
/// extruded buildings (real footprints & heights), streets, parks, water. One mesh per material for speed on phones.
public class CityBuilder : MonoBehaviour
{
    public Material wallMat, roofMat, roadMat, walkMat, parkMat, waterMat, groundMat, landmarkMat;
    public List<Vector3> roadPoints = new();          // spawn spots on streets (for hero / clues)
    public Bounds landmark;                           // biggest named building near the centre

    public void Build(LocationData d)
    {
        foreach (Transform c in transform) Destroy(c.gameObject);
        roadPoints.Clear();
        var ground = GameObject.CreatePrimitive(PrimitiveType.Cube); ground.name = "Ground";
        ground.transform.SetParent(transform); ground.transform.localScale = new Vector3(700, 1, 700); ground.transform.position = new Vector3(0, -0.5f, 0);
        ground.GetComponent<Renderer>().sharedMaterial = groundMat;

        var walls = new MeshData(); var roofs = new MeshData(); var mark = new MeshData();
        // the landmark = largest NAMED building, favouring ones near the centre
        int best = -1; float bestScore = 0;
        for (int i = 0; i < d.buildings.Length; i++)
        {
            var b = d.buildings[i]; if (string.IsNullOrEmpty(b.name)) continue;
            var poly = Pts(b.p, 0); if (poly.Count < 3) continue;
            float s = Mathf.Abs(Area(poly)) / (1 + Centroid(poly).magnitude * 0.05f);
            if (s > bestScore) { bestScore = s; best = i; }
        }
        landmark = new Bounds(Vector3.zero, Vector3.one * 10);
        for (int i = 0; i < d.buildings.Length; i++)
        {
            var b = d.buildings[i];
            var poly = Pts(b.p, 0);
            if (poly.Count < 3) continue;
            if (Area(poly) < 0) poly.Reverse();          // counter-clockwise from above
            float top = Mathf.Max(b.h, b.min + 3);
            if (i == best) { Extrude(mark, mark, poly, b.min, top); landmark = BoundsOf(poly, top); }
            else Extrude(walls, roofs, poly, b.min, top);
        }
        Make("Buildings", walls, wallMat, true);
        Make("Roofs", roofs, roofMat, true);
        Make("Landmark", mark, landmarkMat, true);

        var roads = new MeshData(); var walks = new MeshData();
        foreach (var r in d.roads)
        {
            var line = Pts(r.p, 0);
            bool foot = r.kind is "footway" or "path" or "pedestrian" or "steps" or "cycleway";
            Strip(foot ? walks : roads, line, r.w, foot ? 0.03f : 0.02f);
            foreach (var p in line) if (p.magnitude < 200) roadPoints.Add(p);
        }
        Make("Roads", roads, roadMat, false); Make("Walkways", walks, walkMat, false);

        var parks = new MeshData(); foreach (var p in d.parks) Flat(parks, Pts(p.p, 0), 0.01f); Make("Parks", parks, parkMat, false);
        var water = new MeshData(); foreach (var w in d.water) Flat(water, Pts(w.p, 0), 0.015f); Make("Water", water, waterMat, false);
        if (roadPoints.Count == 0) roadPoints.Add(new Vector3(0, 0, -20));
    }

    // ---------- geometry ----------
    class MeshData
    {
        public List<Vector3> v = new(); public List<Vector2> uv = new(); public List<int> t = new();
        public void Append(MeshData o) { int b = v.Count; v.AddRange(o.v); uv.AddRange(o.uv); foreach (var i in o.t) t.Add(i + b); }
    }
    static List<Vector3> Pts(float[] f, float y) { var l = new List<Vector3>(); for (int i = 0; i + 1 < f.Length; i += 2) l.Add(new Vector3(f[i], y, f[i + 1])); return l; }
    static float Area(List<Vector3> p) { float a = 0; for (int i = 0; i < p.Count; i++) { var q = p[(i + 1) % p.Count]; a += p[i].x * q.z - q.x * p[i].z; } return a * 0.5f; }
    static Vector3 Centroid(List<Vector3> p) { Vector3 c = Vector3.zero; foreach (var q in p) c += q; return c / p.Count; }
    static Bounds BoundsOf(List<Vector3> p, float h) { var b = new Bounds(p[0], Vector3.zero); foreach (var q in p) { b.Encapsulate(q); b.Encapsulate(q + Vector3.up * h); } return b; }

    static void Extrude(MeshData walls, MeshData roof, List<Vector3> poly, float y0, float y1)
    {
        float run = 0;
        for (int i = 0; i < poly.Count; i++)
        {
            Vector3 a = poly[i], b = poly[(i + 1) % poly.Count]; float len = Vector3.Distance(a, b);
            int s = walls.v.Count;
            walls.v.Add(a + Vector3.up * y0); walls.v.Add(b + Vector3.up * y0); walls.v.Add(b + Vector3.up * y1); walls.v.Add(a + Vector3.up * y1);
            walls.uv.Add(new Vector2(run / 4, y0 / 4)); walls.uv.Add(new Vector2((run + len) / 4, y0 / 4)); walls.uv.Add(new Vector2((run + len) / 4, y1 / 4)); walls.uv.Add(new Vector2(run / 4, y1 / 4));
            walls.t.AddRange(new[] { s, s + 2, s + 1, s, s + 3, s + 2 });
            run += len;
        }
        Flat(roof, poly, y1);
    }

    static void Flat(MeshData m, List<Vector3> poly, float y)
    {
        if (poly.Count > 1 && (poly[0] - poly[^1]).sqrMagnitude < 0.01f) poly = poly.GetRange(0, poly.Count - 1);
        if (poly.Count < 3) return;
        if (Area(poly) < 0) { poly = new List<Vector3>(poly); poly.Reverse(); }
        int s = m.v.Count;
        foreach (var p in poly) { m.v.Add(new Vector3(p.x, y, p.z)); m.uv.Add(new Vector2(p.x / 6, p.z / 6)); }
        foreach (var i in EarClip(poly)) m.t.Add(s + i);
    }

    static List<int> EarClip(List<Vector3> p)
    {
        var res = new List<int>(); var idx = new List<int>(); for (int i = 0; i < p.Count; i++) idx.Add(i);
        int guard = 0;
        while (idx.Count > 3 && guard++ < 5000)
        {
            bool cut = false;
            for (int i = 0; i < idx.Count; i++)
            {
                int a = idx[(i + idx.Count - 1) % idx.Count], b = idx[i], c = idx[(i + 1) % idx.Count];
                if (Cross(p[a], p[b], p[c]) <= 0) continue;   // reflex
                bool inside = false;
                foreach (int k in idx) if (k != a && k != b && k != c && InTri(p[k], p[a], p[b], p[c])) { inside = true; break; }
                if (inside) continue;
                res.AddRange(new[] { a, c, b }); idx.RemoveAt(i); cut = true; break;
            }
            if (!cut) break;   // degenerate polygon: give up on the rest rather than hang
        }
        if (idx.Count == 3) res.AddRange(new[] { idx[0], idx[2], idx[1] });
        return res;
    }
    static float Cross(Vector3 a, Vector3 b, Vector3 c) => (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x);
    static bool InTri(Vector3 p, Vector3 a, Vector3 b, Vector3 c) => Cross(a, b, p) >= 0 && Cross(b, c, p) >= 0 && Cross(c, a, p) >= 0;

    static void Strip(MeshData m, List<Vector3> line, float w, float y)
    {
        for (int i = 0; i + 1 < line.Count; i++)
        {
            Vector3 a = line[i], b = line[i + 1], d = (b - a); if (d.sqrMagnitude < 1e-4f) continue;
            Vector3 n = Vector3.Cross(Vector3.up, d.normalized) * (w / 2); float len = d.magnitude;
            int s = m.v.Count;
            m.v.Add(a - n + Vector3.up * y); m.v.Add(a + n + Vector3.up * y); m.v.Add(b + n + Vector3.up * y); m.v.Add(b - n + Vector3.up * y);
            m.uv.Add(new Vector2(0, 0)); m.uv.Add(new Vector2(w / 6, 0)); m.uv.Add(new Vector2(w / 6, len / 6)); m.uv.Add(new Vector2(0, len / 6));
            m.t.AddRange(new[] { s, s + 2, s + 1, s, s + 3, s + 2 });
            // round joint so corners don't show gaps
            if (i + 2 < line.Count) Disc(m, b, w / 2, y);
        }
    }
    static void Disc(MeshData m, Vector3 c, float r, float y)
    {
        int s = m.v.Count; m.v.Add(c + Vector3.up * y); m.uv.Add(Vector2.zero);
        for (int k = 0; k < 8; k++) { float a = k * Mathf.PI / 4; m.v.Add(c + new Vector3(Mathf.Cos(a) * r, y, Mathf.Sin(a) * r)); m.uv.Add(Vector2.zero); }
        for (int k = 0; k < 8; k++) m.t.AddRange(new[] { s, s + 1 + (k + 1) % 8, s + 1 + k });
    }

    void Make(string name, MeshData d, Material mat, bool collide)
    {
        if (d.v.Count == 0) return;
        var mesh = new Mesh { name = name, indexFormat = UnityEngine.Rendering.IndexFormat.UInt32 };
        mesh.SetVertices(d.v); mesh.SetUVs(0, d.uv); mesh.SetTriangles(d.t, 0); mesh.RecalculateNormals(); mesh.RecalculateBounds();
        var g = new GameObject(name, typeof(MeshFilter), typeof(MeshRenderer));
        g.transform.SetParent(transform, false); g.GetComponent<MeshFilter>().sharedMesh = mesh; g.GetComponent<MeshRenderer>().sharedMaterial = mat;
        if (collide) g.AddComponent<MeshCollider>().sharedMesh = mesh;
    }
}
