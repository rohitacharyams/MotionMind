using System;
using System.Collections.Generic;
using UnityEngine;
using Random = UnityEngine.Random;

[Serializable] public class OsmShape { public float[] p; public float h; public float w; public string name; public string kind; public float min; }
[Serializable] public class LandmarkSpec { public string kind; public float lat, lon, h, w, d; }
[Serializable] public class LocationData
{
    public string id, name, city, credit; public float lat, lon; public string[] clues, facts;
    public LandmarkSpec lm; public float[] wall, ground;
    public OsmShape[] buildings, roads, parks, water;
    public static LocationData Load(string id) => JsonUtility.FromJson<LocationData>(Resources.Load<TextAsset>("Locations/" + id).text);
    /// local metres (x east, z north) of a lat/lon relative to this location's centre
    public Vector3 Local(float la, float lo) => new((lo - lon) * 111320f * Mathf.Cos(lat * Mathf.Deg2Rad), 0, (la - lat) * 110540f);
    public Vector3 LandmarkPos => lm != null && lm.lat != 0 ? Local(lm.lat, lm.lon) : Vector3.zero;
}
[Serializable] public class LocationIndex { public string[] ids; }

/// Builds a walkable 3D neighbourhood from baked OpenStreetMap data at runtime:
/// extruded buildings (real footprints & heights), streets, parks, water. One mesh per material for speed on phones.
public class CityBuilder : MonoBehaviour
{
    public Material wallMat, roofMat, roadMat, walkMat, parkMat, waterMat, groundMat, landmarkMat;
    [Tooltip("Plain lit template; runtime materials are cloned from it so the shader variant ships in the build.")] public Material baseMat;
    [Tooltip("Emissive template (_EMISSION on).")] public Material glowMat;
    [Tooltip("Alpha-cutout template for tree billboards (saved as an asset so the variant ships).")] public Material cutoutMat;
    public List<Vector3> roadPoints = new();          // spawn spots on streets (for hero / clues)
    public List<List<Vector3>> walkPaths = new();     // pavement polylines for pedestrians
    public Bounds landmark;                           // the hero landmark's bounds
    public float landmarkRadius;
    public Vector3 landmarkPos;
    Texture2D facade;

    public Material M(Color c, float gloss = 0.2f, float metal = 0f)
    {
        var m = new Material(baseMat) { color = c }; m.SetFloat("_Glossiness", gloss); m.SetFloat("_Metallic", metal); return m;
    }
    public Material Glow(Color c, float power = 2f)
    {
        var m = new Material(glowMat) { color = c }; m.SetColor("_EmissionColor", c * power); return m;
    }

    public void Build(LocationData d)
    {
        foreach (Transform c in transform) { if (Application.isPlaying) Destroy(c.gameObject); else DestroyImmediate(c.gameObject); }
        roadPoints.Clear();
        Random.InitState(d.id.GetHashCode());

        // ---- per-city look: facade colour with real window grid ----
        Color wallC = d.wall is { Length: 3 } ? new Color(d.wall[0], d.wall[1], d.wall[2]) : new Color(0.8f, 0.78f, 0.74f);
        Color groundC = d.ground is { Length: 3 } ? new Color(d.ground[0], d.ground[1], d.ground[2]) : new Color(0.6f, 0.6f, 0.58f);
        if (facade) { if (Application.isPlaying) Destroy(facade); else DestroyImmediate(facade); }
        facade = FacadeTexture(wallC);
        wallMat.mainTexture = facade; wallMat.color = Color.white; wallMat.mainTextureScale = Vector2.one;
        groundMat.color = groundC;
        roofMat.color = wallC * 0.55f + new Color(0.1f, 0.1f, 0.1f);

        var ground = GameObject.CreatePrimitive(PrimitiveType.Cube); ground.name = "Ground";
        ground.transform.SetParent(transform); ground.transform.localScale = new Vector3(900, 1, 900); ground.transform.position = new Vector3(0, -0.5f, 0);
        ground.GetComponent<Renderer>().sharedMaterial = groundMat;

        // ---- hero landmark (hand-modelled), OSM buildings on its footprint are dropped ----
        Vector3 lmPos = d.LandmarkPos; landmarkPos = lmPos;
        var lmRoot = new GameObject("Landmark").transform; lmRoot.SetParent(transform, false);
        landmarkRadius = Landmarks.Build(d, this, lmRoot, lmPos, out landmark);

        var walls = new MeshData(); var roofs = new MeshData();
        foreach (var b in d.buildings)
        {
            var poly = Pts(b.p, 0);
            if (poly.Count < 3) continue;
            if (Vector3.Distance(Centroid(poly), lmPos) < landmarkRadius) continue;
            if (Area(poly) < 0) poly.Reverse();          // counter-clockwise from above
            Extrude(walls, roofs, poly, b.min, Mathf.Max(b.h, b.min + 3));
        }
        Make("Buildings", walls, wallMat, true);
        Make("Roofs", roofs, roofMat, true);

        var roads = new MeshData(); var walks = new MeshData();
        foreach (var r in d.roads)
        {
            var line = Pts(r.p, 0);
            bool foot = r.kind is "footway" or "path" or "pedestrian" or "steps" or "cycleway";
            Strip(foot ? walks : roads, line, r.w, foot ? 0.03f : 0.02f);
        }
        Make("Roads", roads, roadMat, false); Make("Walkways", walks, walkMat, false);

        var parks = new MeshData(); foreach (var p in d.parks) Flat(parks, Pts(p.p, 0), 0.01f); Make("Parks", parks, parkMat, false);
        var water = new MeshData(); foreach (var w in d.water) Flat(water, Pts(w.p, 0), 0.015f); Make("Water", water, waterMat, false);

        Physics.SyncTransforms();
        StreetProps.Build(d, this, transform, lmPos);
        Physics.SyncTransforms();

        // spawn/clue spots: on a street, outside every building, outside the landmark
        foreach (var r in d.roads)
            foreach (var p in Pts(r.p, 0))
                if (p.magnitude < 220 && Vector3.Distance(p, lmPos) > landmarkRadius + 4 && IsOpenGround(p)) roadPoints.Add(p);
        if (roadPoints.Count == 0) roadPoints.Add(lmPos + new Vector3(0, 0, -landmarkRadius - 20));

        // pavements: footpaths as-is, and the edge of each street, broken wherever something blocks the way
        walkPaths.Clear();
        foreach (var r in d.roads)
        {
            var line = Pts(r.p, 0);
            bool foot = r.kind is "footway" or "path" or "pedestrian" or "steps";
            if (!foot && r.w < 6) continue;
            foreach (float sd in foot ? new[] { 0f } : new[] { -1f, 1f })
            {
                var cur = new List<Vector3>();
                for (int i = 0; i < line.Count; i++)
                {
                    Vector3 dir = (i + 1 < line.Count ? line[i + 1] - line[i] : line[i] - line[i - 1]); dir.y = 0;
                    if (dir.sqrMagnitude < 1e-4f) continue;
                    Vector3 p = line[i] + Vector3.Cross(Vector3.up, dir.normalized) * sd * (r.w / 2 + 0.6f);
                    bool ok = p.magnitude < 230 && Vector3.Distance(p, lmPos) > landmarkRadius + 3 && IsOpenGround(p)
                              && (cur.Count == 0 || !Physics.Linecast(cur[^1] + Vector3.up, p + Vector3.up));
                    if (ok) cur.Add(p);
                    else { if (cur.Count >= 2) walkPaths.Add(cur); cur = new List<Vector3>(); if (IsOpenGround(p)) cur.Add(p); }
                }
                if (cur.Count >= 2) walkPaths.Add(cur);
            }
        }
    }

    /// true if nothing solid is above this ground point (not inside a building/landmark)
    public static bool IsOpenGround(Vector3 p)
    {
        if (Physics.Raycast(new Vector3(p.x, 600, p.z), Vector3.down, out var hit, 700, ~0, QueryTriggerInteraction.Ignore))
            return hit.point.y < 0.6f;
        return true;
    }

    /// One window bay (4 m wide x 4 m tall, matching the wall UVs): wall colour, sill band, glass with frame.
    static Texture2D FacadeTexture(Color wall)
    {
        const int N = 128; var t = new Texture2D(N, N, TextureFormat.RGB24, true) { wrapMode = TextureWrapMode.Repeat, anisoLevel = 4 };
        var px = new Color[N * N];
        Color glass = new(0.16f, 0.22f, 0.3f), frame = wall * 0.7f, band = wall * 0.88f;
        for (int y = 0; y < N; y++)
            for (int x = 0; x < N; x++)
            {
                Color c = wall * (0.94f + 0.06f * Mathf.PerlinNoise(x * 0.15f, y * 0.15f));
                if (y < 10) c = band;                                                   // floor band
                bool win = x > 34 && x < 94 && y > 26 && y < 108;
                bool fr = x > 30 && x < 98 && y > 22 && y < 112;
                if (fr) c = frame;
                if (win) { float g = (y - 26f) / 82f; c = Color.Lerp(glass, glass * 1.8f + new Color(0.05f, 0.05f, 0.05f), g * 0.6f); if (x == 64) c = frame; }
                px[y * N + x] = c;
            }
        t.SetPixels(px); t.Apply(true); return t;
    }

    // ---------- geometry ----------
    class MeshData
    {
        public List<Vector3> v = new(); public List<Vector2> uv = new(); public List<int> t = new();
        public void Append(MeshData o) { int b = v.Count; v.AddRange(o.v); uv.AddRange(o.uv); foreach (var i in o.t) t.Add(i + b); }
    }
    internal static List<Vector3> Pts(float[] f, float y) { var l = new List<Vector3>(); for (int i = 0; i + 1 < f.Length; i += 2) l.Add(new Vector3(f[i], y, f[i + 1])); return l; }
    internal static float Area(List<Vector3> p) { float a = 0; for (int i = 0; i < p.Count; i++) { var q = p[(i + 1) % p.Count]; a += p[i].x * q.z - q.x * p[i].z; } return a * 0.5f; }
    internal static Vector3 Centroid(List<Vector3> p) { Vector3 c = Vector3.zero; foreach (var q in p) c += q; return c / p.Count; }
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
