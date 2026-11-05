using System.Collections.Generic;
using System.Linq;
using UnityEngine;

/// Realistic trees as camera-facing "billboards" baked from Poly Haven photo-scanned trees (CC0).
/// 8 triangles each, so a street can have hundreds on a phone. Per city: broadleaf / palm / conifer / shrubs.
public static class TreeBillboards
{
    [System.Serializable] class Item { public string id, kind; public float w, h, ground, trunk; }
    [System.Serializable] class Meta { public Item[] items; }
    static Meta meta; static readonly Dictionary<string, Material> mats = new();

    static Meta M => meta ??= JsonUtility.FromJson<Meta>(Resources.Load<TextAsset>("Trees/trees").text);

    public static bool Available => Resources.Load<TextAsset>("Trees/trees") != null;

    /// cutout material that shades the leaves with the scene's sun/ambient
    static Material Mat(Item it, Material template)
    {
        if (mats.TryGetValue(it.id, out var m) && m) return m;
        var tex = Resources.Load<Texture2D>("Trees/" + it.id);
        m = new Material(template) { name = "Tree_" + it.id, mainTexture = tex, color = Color.white };   // template is already cutout-configured
        mats[it.id] = m; return m;
    }

    static Mesh cross;
    /// two crossed vertical quads (4 faces incl. backs), base at y=0, 1 unit wide/tall
    static Mesh Cross
    {
        get
        {
            if (cross) return cross;
            var v = new List<Vector3>(); var uv = new List<Vector2>(); var t = new List<int>(); var n = new List<Vector3>();
            foreach (float a in new[] { 0f, 90f })
            {
                var r = Quaternion.Euler(0, a, 0);
                foreach (int side in new[] { 1, -1 })
                {
                    int s = v.Count;
                    v.Add(r * new Vector3(-0.5f, 0, 0)); v.Add(r * new Vector3(0.5f, 0, 0)); v.Add(r * new Vector3(0.5f, 1, 0)); v.Add(r * new Vector3(-0.5f, 1, 0));
                    uv.AddRange(new[] { new Vector2(0, 0), new Vector2(1, 0), new Vector2(1, 1), new Vector2(0, 1) });
                    for (int k = 0; k < 4; k++) n.Add(Vector3.up * 0.6f + r * Vector3.forward * side * 0.4f);   // soft up-facing normals: leaves look lit, not flat
                    if (side == 1) t.AddRange(new[] { s, s + 2, s + 1, s, s + 3, s + 2 }); else t.AddRange(new[] { s, s + 1, s + 2, s, s + 2, s + 3 });
                }
            }
            cross = new Mesh { name = "TreeCross" }; cross.SetVertices(v); cross.SetUVs(0, uv); cross.SetNormals(n); cross.SetTriangles(t, 0);
            return cross;
        }
    }

    public static List<string> KindsFor(string city) => city switch
    {
        "burj_khalifa" or "marina_bay" or "gateway_india" or "giza" or "petronas" or "sydney_opera" => new() { "broadleaf", "palm" },
        "st_basil" or "brandenburg" => new() { "broadleaf", "conifer" },
        "colosseum" or "taj_mahal" or "india_gate" => new() { "broadleaf", "conifer" },
        _ => new() { "broadleaf" },
    };

    /// adds a tree of a suitable kind at p, scaled to a realistic height
    public static void Add(Kit k, Material template, Vector3 p, string city, bool shrub, float targetHeight)
    {
        var kinds = shrub ? new List<string> { "shrub" } : KindsFor(city);
        var pool = M.items.Where(i => kinds.Contains(i.kind) && i.h > 0.5f).ToList();
        if (pool.Count == 0) return;
        var it = pool[Random.Range(0, pool.Count)];
        float s = targetHeight * Random.Range(0.85f, 1.2f) / it.h;      // real-world scale for this kind
        var pos = p + Vector3.down * Mathf.Max(0, it.ground) * s;
        k.Add(Cross, Mat(it, template), pos, Quaternion.Euler(0, Random.Range(0f, 90f), 0), new Vector3(it.w * s, it.h * s, it.w * s));
        if (!shrub) k.Column(TrunkMat(trunkTemplate), p, 0.12f * Mathf.Sqrt(s), Mathf.Min(1.5f, it.h * s * 0.3f), true);  // solid trunk to bump into
    }

    public static Material trunkTemplate;

    static Material trunk;
    static Material TrunkMat(Material template) => trunk ? trunk : trunk = new Material(template) { color = new Color(0.25f, 0.19f, 0.13f), name = "Trunk" };
}
