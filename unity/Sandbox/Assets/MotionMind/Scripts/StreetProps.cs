using System.Collections.Generic;
using UnityEngine;

/// Street dressing so each place reads as a real city: lamp posts, street trees, park trees, parked cars,
/// with city-specific touches (yellow cabs in New York, cypress trees in Agra/Rome, palms in Dubai/Singapore).
public static class StreetProps
{
    public static void Build(LocationData d, CityBuilder cb, Transform parent, Vector3 lm)
    {
        var k = new Kit();
        var metal = cb.M(new Color(0.16f, 0.17f, 0.18f), 0.5f, 0.6f);
        var lampGlow = cb.Glow(new Color(1f, 0.85f, 0.6f), 1.2f);
        var bark = cb.M(new Color(0.3f, 0.22f, 0.15f), 0.05f);
        var leaves = new[] { cb.M(new Color(0.2f, 0.42f, 0.18f), 0.08f), cb.M(new Color(0.28f, 0.5f, 0.2f), 0.08f), cb.M(new Color(0.16f, 0.36f, 0.2f), 0.08f) };
        var glass = cb.M(new Color(0.1f, 0.12f, 0.15f), 0.9f, 0.3f);
        var tyre = cb.M(new Color(0.05f, 0.05f, 0.05f), 0.1f);
        Color[] palette = d.id switch
        {
            "times_square" => new[] { new Color(1f, 0.78f, 0.05f), new Color(1f, 0.78f, 0.05f), new Color(1f, 0.78f, 0.05f), new Color(0.1f, 0.1f, 0.12f), new Color(0.85f, 0.85f, 0.85f) },
            "shibuya" => new[] { new Color(0.95f, 0.95f, 0.95f), new Color(0.08f, 0.08f, 0.1f), new Color(0.6f, 0.62f, 0.65f), new Color(0.15f, 0.5f, 0.3f) },
            "big_ben" => new[] { new Color(0.8f, 0.05f, 0.08f), new Color(0.05f, 0.05f, 0.06f), new Color(0.7f, 0.7f, 0.72f) },
            _ => new[] { new Color(0.85f, 0.85f, 0.85f), new Color(0.1f, 0.1f, 0.12f), new Color(0.6f, 0.08f, 0.08f), new Color(0.15f, 0.25f, 0.55f), new Color(0.55f, 0.56f, 0.58f) },
        };
        var carMats = new List<Material>(); foreach (var c in palette) carMats.Add(cb.M(c, 0.8f, 0.4f));
        bool cypress = d.id is "taj_mahal" or "colosseum" or "india_gate";
        bool palm = d.id is "burj_khalifa" or "marina_bay" or "gateway_india" or "giza" or "petronas";
        int lamps = 0, trees = 0, cars = 0;

        foreach (var r in d.roads)
        {
            var line = CityBuilder.Pts(r.p, 0);
            bool foot = r.kind is "footway" or "path" or "pedestrian" or "steps" or "cycleway";
            float carry = 0;
            for (int i = 0; i + 1 < line.Count; i++)
            {
                Vector3 a = line[i], b = line[i + 1], dir = b - a; float len = dir.magnitude; if (len < 0.5f) continue; dir /= len;
                Vector3 side = Vector3.Cross(Vector3.up, dir);
                for (float s = carry; s < len; s += foot ? 13 : 24)
                {
                    Vector3 p = a + dir * s; carry = s + (foot ? 13 : 24) - len;
                    if (p.magnitude > 260 || Vector3.Distance(p, lm) < 25) continue;
                    if (!foot && r.w >= 5 && lamps < 420)
                        foreach (float sd in new[] { -1f, 1f })
                        {
                            Vector3 q = p + side * sd * (r.w / 2 + 1.0f);
                            if (!CityBuilder.IsOpenGround(q)) continue;
                            k.Column(metal, q, 0.09f, 6.2f);
                            k.Beam(metal, q + Vector3.up * 6.1f, q + Vector3.up * 6.1f - side * sd * 1.4f, 0.1f);
                            k.Box(lampGlow, q + Vector3.up * 5.95f - side * sd * 1.4f, new Vector3(0.5f, 0.18f, 0.3f), Mathf.Atan2(side.x, side.z) * Mathf.Rad2Deg, false);
                            lamps++;
                        }
                    if (trees < 650 && !foot && r.w >= 8 && Random.value < 0.6f)
                    {
                        Vector3 q = p - side * (r.w / 2 + 2.6f) + dir * 6;
                        if (CityBuilder.IsOpenGround(q)) { PlaceTree(k, q, bark, leaves[trees % 3], cypress, palm, d.id, cb, false); trees++; }
                        Vector3 sh = q + dir * 3;
                        if (Random.value < 0.5f && CityBuilder.IsOpenGround(sh)) PlaceTree(k, sh, bark, leaves[0], false, false, d.id, cb, true);
                    }
                    if (!foot && r.w >= 8 && cars < 160 && Random.value < 0.45f)
                    {
                        Vector3 q = p + side * (r.w / 4) * (Random.value < 0.5f ? 1 : -1) + dir * 11;
                        if (CityBuilder.IsOpenGround(q)) { Car(k, q, dir, carMats[Random.Range(0, carMats.Count)], glass, tyre); cars++; }
                    }
                }
            }
        }
        // park trees
        foreach (var pk in d.parks)
        {
            var poly = CityBuilder.Pts(pk.p, 0); if (poly.Count < 3) continue;
            Bounds bb = new(poly[0], Vector3.zero); foreach (var q in poly) bb.Encapsulate(q);
            int want = Mathf.Clamp((int)(bb.size.x * bb.size.z / 400), 0, 18);
            for (int i = 0; i < want * 3 && want > 0 && trees < 900; i++)
            {
                var q = new Vector3(Random.Range(bb.min.x, bb.max.x), 0, Random.Range(bb.min.z, bb.max.z));
                if (q.magnitude > 260 || !Inside(poly, q) || Vector3.Distance(q, lm) < 30 || !CityBuilder.IsOpenGround(q)) continue;
                Tree(k, q, bark, leaves[i % 3], cypress, palm, d.id, cb); trees++; want--;
            }
        }
        k.Build(parent, "Props");
    }

    static void Tree(Kit k, Vector3 q, Material bark, Material leaf, bool cypress, bool palm, string city, CityBuilder cb)
        => PlaceTree(k, q, bark, leaf, cypress, palm, city, cb, Random.value < 0.3f);

    /// photo-real billboard tree when the baked set is available, otherwise the simple shapes below
    static void PlaceTree(Kit k, Vector3 q, Material bark, Material leaf, bool cypress, bool palm, string city, CityBuilder cb, bool shrub)
    {
        if (TreeBillboards.Available && cb.cutoutMat) { TreeBillboards.trunkTemplate = cb.baseMat; TreeBillboards.Add(k, cb.cutoutMat, q, city, shrub, shrub ? 1.3f : Random.Range(6.5f, 10f)); return; }
        if (!shrub) Tree(k, q, bark, leaf, cypress, palm);
    }

    static void Tree(Kit k, Vector3 q, Material bark, Material leaf, bool cypress, bool palm)
    {
        float s = Random.Range(0.8f, 1.25f);
        if (palm)
        {
            k.Column(bark, q, 0.18f, 7 * s);
            for (int f = 0; f < 6; f++)
            {
                var r = Quaternion.Euler(0, f * 60 + Random.Range(-10, 10), 0);
                k.Beam(leaf, q + Vector3.up * 7 * s, q + Vector3.up * 6 * s + r * Vector3.forward * 3 * s, 0.35f);
            }
        }
        else if (cypress)
        {
            k.Column(bark, q, 0.15f, 1.2f);
            k.Add(Kit.Sphere, leaf, q + Vector3.up * 4.5f * s, Quaternion.identity, new Vector3(1.6f, 8, 1.6f) * s);
        }
        else
        {
            k.Column(bark, q, 0.18f * s, 3.2f * s);
            k.Add(Kit.Sphere, leaf, q + Vector3.up * 4.6f * s, Quaternion.Euler(0, Random.Range(0, 360), 0), new Vector3(4.2f, 3.6f, 4.2f) * s);
            k.Add(Kit.Sphere, leaf, q + new Vector3(0.8f, 5.6f, 0.4f) * s, Quaternion.identity, new Vector3(2.8f, 2.4f, 2.8f) * s);
        }
    }

    static Material head, tail;
    static void Car(Kit k, Vector3 q, Vector3 dir, Material body, Material glass, Material tyre)
    {
        float yaw = Mathf.Atan2(dir.x, dir.z) * Mathf.Rad2Deg; var r = Quaternion.Euler(0, yaw, 0);
        Vector3 P(float x, float y, float z) => q + r * new Vector3(x, y, z);
        // body: lower hull, bonnet slope, boot, bumpers - reads as a real car instead of a brick
        k.Add(Kit.Cube, body, P(0, 0.55f, 0), r, new Vector3(1.8f, 0.5f, 4.4f), true);
        k.Add(Kit.Cube, body, P(0, 0.86f, 1.45f), r * Quaternion.Euler(6, 0, 0), new Vector3(1.76f, 0.16f, 1.4f));
        k.Add(Kit.Cube, body, P(0, 0.86f, -1.7f), r, new Vector3(1.76f, 0.18f, 0.9f));
        k.Add(Kit.Cube, tyre, P(0, 0.42f, 2.22f), r, new Vector3(1.82f, 0.22f, 0.08f));
        k.Add(Kit.Cube, tyre, P(0, 0.42f, -2.22f), r, new Vector3(1.82f, 0.22f, 0.08f));
        // cabin with sloped windscreen and rear glass
        k.Add(Kit.Cube, glass, P(0, 1.13f, -0.15f), r, new Vector3(1.6f, 0.52f, 1.9f));
        k.Add(Kit.Cube, glass, P(0, 1.05f, 0.9f), r * Quaternion.Euler(-35, 0, 0), new Vector3(1.56f, 0.06f, 0.75f));
        k.Add(Kit.Cube, glass, P(0, 1.05f, -1.22f), r * Quaternion.Euler(35, 0, 0), new Vector3(1.56f, 0.06f, 0.65f));
        k.Add(Kit.Cube, body, P(0, 1.42f, -0.15f), r, new Vector3(1.6f, 0.06f, 1.8f));
        foreach (float x in new[] { -0.81f, 0.81f }) k.Add(Kit.Cube, body, P(x, 1.13f, -0.15f), r, new Vector3(0.06f, 0.55f, 0.12f));
        // lights
        head ??= new Material(glass) { color = Color.white }; head.EnableKeyword("_EMISSION"); head.SetColor("_EmissionColor", new Color(1f, 0.95f, 0.8f) * 1.5f);
        tail ??= new Material(glass) { color = new Color(0.6f, 0.02f, 0.02f) }; tail.EnableKeyword("_EMISSION"); tail.SetColor("_EmissionColor", new Color(1f, 0.05f, 0.05f) * 0.8f);
        foreach (float x in new[] { -0.65f, 0.65f }) { k.Add(Kit.Cube, head, P(x, 0.68f, 2.21f), r, new Vector3(0.36f, 0.12f, 0.04f)); k.Add(Kit.Cube, tail, P(x, 0.82f, -2.21f), r, new Vector3(0.32f, 0.12f, 0.04f)); }
        foreach (float x in new[] { -0.82f, 0.82f }) foreach (float z in new[] { -1.4f, 1.4f })
        {
            k.Add(Kit.Cyl, tyre, P(x, 0.34f, z), r * Quaternion.Euler(0, 0, 90), new Vector3(0.66f, 0.12f, 0.66f));
            k.Add(Kit.Cyl, glass, P(x * 1.01f, 0.34f, z), r * Quaternion.Euler(0, 0, 90), new Vector3(0.38f, 0.125f, 0.38f));   // hubcap
        }
    }

    static bool Inside(List<Vector3> poly, Vector3 p)
    {
        bool c = false;
        for (int i = 0, j = poly.Count - 1; i < poly.Count; j = i++)
            if ((poly[i].z > p.z) != (poly[j].z > p.z) && p.x < (poly[j].x - poly[i].x) * (p.z - poly[i].z) / (poly[j].z - poly[i].z) + poly[i].x) c = !c;
        return c;
    }
}
