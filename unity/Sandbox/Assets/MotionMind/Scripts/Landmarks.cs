using UnityEngine;

/// Hand-modelled (procedural) versions of each world landmark, built from primitives so they need no downloads
/// and stay light on phones. Each returns the radius around which OSM buildings are removed.
public static class Landmarks
{
    class LK
    {
        public Kit k = new(); public Vector3 o; public Quaternion q;
        public LK(Vector3 origin, float yaw) { o = origin; q = Quaternion.Euler(0, yaw, 0); }
        public Vector3 P(float x, float y, float z) => o + q * new Vector3(x, y, z);
        public Vector3 P(Vector3 l) => o + q * l;
        public void Box(Material m, Vector3 c, Vector3 s, bool col = true, float yaw = 0) => k.Add(Kit.Cube, m, P(c), q * Quaternion.Euler(0, yaw, 0), s, col);
        public void Col(Material m, Vector3 b, float r, float h, bool col = true) => k.Add(Kit.Cyl, m, P(b) + Vector3.up * h / 2, q, new Vector3(r * 2, h / 2, r * 2), col);
        public void Sph(Material m, Vector3 c, Vector3 s, bool col = false, Vector3 euler = default) => k.Add(Kit.Sphere, m, P(c), q * Quaternion.Euler(euler), s, col);
        public void Cone(Material m, Vector3 b, float r, float h) => k.Add(Kit.Cone, m, P(b), q, new Vector3(r * 2, h, r * 2));
        public void Pyr(Material m, Vector3 b, float sx, float h, float sz, bool col = false, float yaw = 0) => k.Add(Kit.Pyramid, m, P(b), q * Quaternion.Euler(0, yaw, 0), new Vector3(sx, h, sz), col);
        public void Beam(Material m, Vector3 a, Vector3 b, float t, bool col = false) => k.Beam(m, P(a), P(b), t, col);
        /// onion dome: bulb + spike
        public void Onion(Material m, Vector3 b, float r, Material spike)
        {
            Sph(m, b + Vector3.up * r * 0.9f, new Vector3(r * 2, r * 2.3f, r * 2));
            Cone(spike ?? m, b + Vector3.up * r * 1.9f, r * 0.35f, r * 1.4f);
        }
    }

    public static float Build(LocationData d, CityBuilder cb, Transform root, Vector3 p, out Bounds bounds)
    {
        float r = 0;
        var lm = d.lm ?? new LandmarkSpec { kind = "" };
        LK L = new(p, 0);
        switch (lm.kind)
        {
            case "eiffel": r = Eiffel(L, cb); break;
            case "taj": r = Taj(L, cb); break;
            case "colosseum": L = new LK(p, -20); r = Colosseum(L, cb); break;
            case "opera": r = Opera(L, cb); break;
            case "times_square": r = Billboards(L, cb, d, p, true); break;
            case "shibuya": r = Shibuya(L, cb, d, p); break;
            case "clocktower": r = ClockTower(L, cb, lm.h, lm.w); break;
            case "skyscraper": r = Burj(L, cb, lm.h, lm.w); break;
            case "arch": r = Arch(L, cb, lm.h, lm.w, lm.d, d.id == "gateway_india"); break;
            case "gate": L = new LK(p, 90); r = Brandenburg(L, cb, lm.h, lm.w, lm.d); break;
            case "onion": r = StBasil(L, cb); break;
            case "mosque": r = HagiaSophia(L, cb, lm.h, lm.w); break;
            case "spires": r = Sagrada(L, cb, lm.h); break;
            case "mbs": r = MarinaBay(L, cb); break;
            case "palace_gate": r = Tiananmen(L, cb, lm.w, lm.h); break;
            case "pyramid": r = Giza(L, cb, lm.h, lm.w); break;
            case "twin": r = Petronas(L, cb, lm.h, lm.w); break;
        }
        L.k.Build(root, "Landmark");
        bounds = new Bounds(p + Vector3.up * 10, Vector3.one * 20);
        bool first = true;
        foreach (var rd in root.GetComponentsInChildren<Renderer>())
        {
            if (first) { bounds = rd.bounds; first = false; } else bounds.Encapsulate(rd.bounds);
        }
        return r;
    }

    // ---------------- Paris ----------------
    static float Eiffel(LK L, CityBuilder cb)
    {
        var iron = cb.M(new Color(0.42f, 0.33f, 0.25f), 0.35f, 0.4f);
        var deck = cb.M(new Color(0.36f, 0.28f, 0.22f), 0.3f, 0.3f);
        float HW(float y) => y < 57 ? Mathf.Lerp(62, 35, y / 57f) : y < 115 ? Mathf.Lerp(35, 21, (y - 57) / 58f)
                           : y < 276 ? Mathf.Lerp(21, 4.5f, Mathf.Pow((y - 115) / 161f, 0.8f)) : Mathf.Lerp(4.5f, 2f, (y - 276) / 24f);
        Vector3 C(int i, float y) { float h = HW(y); float sx = i is 0 or 3 ? -1 : 1, sz = i < 2 ? -1 : 1; return new Vector3(sx * h, y, sz * h); }
        for (float y = 0; y < 300; y += 10)
        {
            float y2 = Mathf.Min(300, y + 10);
            for (int i = 0; i < 4; i++)
            {
                float t = Mathf.Max(1.0f, HW(y) * 0.2f);
                L.Beam(iron, C(i, y), C(i, y2), t, y < 40);             // legs (solid at street level)
                // lattice bracing on each face
                int j = (i + 1) % 4;
                L.Beam(iron, C(i, y), C(j, y2), 0.45f); L.Beam(iron, C(j, y), C(i, y2), 0.45f);
                if (y < 57) { L.Beam(iron, C(i, y) * 0.92f + Vector3.up * y * 0.08f, C(i, y2) * 0.92f + Vector3.up * y2 * 0.08f, t * 0.6f); }
            }
        }
        // the famous arches between the legs
        for (int f = 0; f < 4; f++)
        {
            int a = f, b = (f + 1) % 4;
            Vector3 pa = C(a, 0), pb = C(b, 0), prev = Vector3.zero;
            for (int s = 0; s <= 16; s++)
            {
                float u = s / 16f; Vector3 bp = Vector3.Lerp(pa, pb, u) * Mathf.Lerp(1, 0.62f, Mathf.Sin(u * Mathf.PI));
                bp.y = 22 + Mathf.Sin(u * Mathf.PI) * 17;
                if (s > 0) L.Beam(iron, prev, bp, 1.1f);
                prev = bp;
            }
        }
        foreach (float y in new[] { 57f, 115f })
        {
            float w = HW(y) * 2 + 8; L.Box(deck, new Vector3(0, y, 0), new Vector3(w, 4, w), false);
            L.Box(cb.Glow(new Color(1f, 0.75f, 0.4f), 0.6f), new Vector3(0, y + 2.6f, 0), new Vector3(w - 2, 1.2f, w - 2), false);
        }
        L.Box(deck, new Vector3(0, 276, 0), new Vector3(16, 6, 16), false);
        L.Col(iron, new Vector3(0, 282, 0), 1.6f, 18, false);
        L.Col(iron, new Vector3(0, 300, 0), 0.5f, 30, false);
        // Champ de Mars lawn in front
        L.Box(cb.M(new Color(0.42f, 0.6f, 0.3f), 0.05f), new Vector3(0, 0.03f, -260), new Vector3(110, 0.05f, 380), false);
        return 75;
    }

    // ---------------- Agra ----------------
    static float Taj(LK L, CityBuilder cb)
    {
        var marble = cb.M(new Color(0.96f, 0.95f, 0.92f), 0.55f);
        var inlay = cb.M(new Color(0.72f, 0.7f, 0.68f), 0.4f);
        var red = cb.M(new Color(0.62f, 0.3f, 0.22f), 0.15f);
        var gold = cb.M(new Color(0.95f, 0.75f, 0.3f), 0.8f, 0.9f);
        var water = cb.M(new Color(0.25f, 0.4f, 0.5f), 0.95f);
        var cypress = cb.M(new Color(0.12f, 0.3f, 0.15f), 0.1f);
        L.Box(red, new Vector3(0, 0.6f, 0), new Vector3(300, 1.2f, 110));                    // red sandstone terrace
        L.Box(marble, new Vector3(0, 4, 0), new Vector3(95, 7, 95));                         // marble plinth
        // main hall with chamfered corners and great arched iwans
        L.Box(marble, new Vector3(0, 23.5f, 0), new Vector3(57, 33, 40));
        L.Box(marble, new Vector3(0, 23.5f, 0), new Vector3(40, 33, 57));
        foreach (float a in new[] { 45f, 135f, 225f, 315f })
        {
            var q = Quaternion.Euler(0, a, 0); L.Box(marble, q * new Vector3(0, 0, 24.5f) + Vector3.up * 23.5f, new Vector3(17, 33, 6), true, a);
        }
        for (int s = 0; s < 4; s++)
        {
            var q = Quaternion.Euler(0, s * 90, 0);
            L.Box(inlay, q * new Vector3(0, 21, 28.6f) + Vector3.zero, new Vector3(15, 25, 0.4f), false, s * 90);
            L.Pyr(inlay, q * new Vector3(0, 33.5f, 28.7f), 15, 5, 0.4f, false, s * 90);
            foreach (float x in new[] { -13.5f, 13.5f })
                foreach (float y in new[] { 13f, 28f })
                    L.Box(inlay, q * new Vector3(x, y, 28.6f), new Vector3(5, 10, 0.4f), false, s * 90);
        }
        // drum + onion dome + finial
        L.Col(marble, new Vector3(0, 40, 0), 14, 9);
        L.Sph(marble, new Vector3(0, 60, 0), new Vector3(31, 36, 31));
        L.Col(gold, new Vector3(0, 77, 0), 0.6f, 6, false); L.Sph(gold, new Vector3(0, 82, 0), Vector3.one * 2.2f); L.Cone(gold, new Vector3(0, 83, 0), 0.5f, 5);
        // four chattris on the roof
        foreach (var c in new[] { new Vector3(-19, 40, -19), new Vector3(19, 40, -19), new Vector3(-19, 40, 19), new Vector3(19, 40, 19) })
        {
            for (int i = 0; i < 4; i++) L.Col(marble, c + Quaternion.Euler(0, i * 90 + 45, 0) * new Vector3(0, 0, 3.4f), 0.5f, 6, false);
            L.Sph(marble, c + Vector3.up * 7.5f, new Vector3(9, 7, 9)); L.Cone(gold, c + Vector3.up * 10.5f, 0.4f, 3);
        }
        // minarets
        foreach (var c in new[] { new Vector3(-44, 7.5f, -44), new Vector3(44, 7.5f, -44), new Vector3(-44, 7.5f, 44), new Vector3(44, 7.5f, 44) })
        {
            L.Col(marble, c, 2.8f, 14); L.Col(marble, c + Vector3.up * 14, 2.5f, 13); L.Col(marble, c + Vector3.up * 27, 2.2f, 13);
            foreach (float y in new[] { 14f, 27f, 40f }) L.Col(marble, c + Vector3.up * y, 3.6f, 0.7f, false);
            for (int i = 0; i < 6; i++) L.Col(marble, c + Vector3.up * 40.7f + Quaternion.Euler(0, i * 60, 0) * new Vector3(0, 0, 2.6f), 0.25f, 3.5f, false);
            L.Sph(marble, c + Vector3.up * 45.5f, new Vector3(6, 5, 6)); L.Cone(gold, c + Vector3.up * 47.8f, 0.3f, 2.5f);
        }
        // mosque (west) and guest house (east) in red sandstone
        foreach (float x in new[] { -120f, 120f })
        {
            L.Box(red, new Vector3(x, 10, 0), new Vector3(56, 18, 24));
            for (int i = -1; i <= 1; i++) L.Sph(marble, new Vector3(x + i * 16, 21, 0), new Vector3(9, 9, 9));
        }
        // char-bagh garden, long reflecting pool, cypress rows, great gate to the south
        L.Box(cb.M(new Color(0.42f, 0.58f, 0.3f), 0.05f), new Vector3(0, 0.02f, -170), new Vector3(290, 0.04f, 230), false);
        L.Box(red, new Vector3(0, 0.08f, -170), new Vector3(14, 0.1f, 230), false);
        L.Box(water, new Vector3(0, 0.16f, -170), new Vector3(6, 0.1f, 220), false);
        L.Box(red, new Vector3(0, 0.08f, -170), new Vector3(290, 0.1f, 10), false);
        for (float z = -275; z < -60; z += 9)
            foreach (float x in new[] { -11f, 11f }) { L.Col(cypress, new Vector3(x, 0, z), 0.25f, 1.5f, false); L.Cone(cypress, new Vector3(x, 1.2f, z), 1.4f, 7.5f); }
        L.Box(red, new Vector3(0, 12, -295), new Vector3(46, 24, 30));
        L.Box(cb.M(new Color(0.15f, 0.1f, 0.08f)), new Vector3(0, 9, -279.8f), new Vector3(12, 16, 0.5f), false);
        // Yamuna river behind
        L.Box(water, new Vector3(0, 0.05f, 140), new Vector3(900, 0.1f, 120), false);
        return 70;
    }

    // ---------------- Rome ----------------
    static float Colosseum(LK L, CityBuilder cb)
    {
        var trav = cb.M(new Color(0.85f, 0.74f, 0.58f), 0.12f);
        var travDark = cb.M(new Color(0.7f, 0.6f, 0.47f), 0.1f);
        var sand = cb.M(new Color(0.82f, 0.7f, 0.5f), 0.05f);
        const int N = 80; float A = 94, B = 78;
        Vector3 E(float t, float s) => new(Mathf.Cos(t) * A * s, 0, Mathf.Sin(t) * B * s);
        float[] tierY = { 0, 10.5f, 22f, 33.5f, 48f };
        for (int i = 0; i < N; i++)
        {
            float t0 = i * Mathf.PI * 2 / N, t1 = (i + 1) * Mathf.PI * 2 / N;
            Vector3 a = E(t0, 1), b = E(t1, 1), mid = (a + b) / 2; float yaw = Mathf.Atan2(b.x - a.x, b.z - a.z) * Mathf.Rad2Deg + 90;
            float len = Vector3.Distance(a, b);
            bool ruined = i > 44 && i < 72;                                       // the broken outer ring on the south side
            int tiers = ruined ? (i % 3 == 0 ? 2 : 3) : 4;
            for (int t = 0; t < tiers; t++)
            {
                float y0 = tierY[t], y1 = tierY[t + 1], h = y1 - y0;
                if (t < 3)
                {
                    L.Box(trav, a + Vector3.up * (y0 + h / 2), new Vector3(2.4f, h, 3.2f), t == 0, yaw);                       // pier
                    L.Box(trav, mid + Vector3.up * (y1 - 1.1f), new Vector3(len, 2.2f, 3.2f), t == 0, yaw);                    // arch lintel
                    L.Box(travDark, mid + Vector3.up * (y0 + 0.4f), new Vector3(len, 0.8f, 3.4f), false, yaw);                // cornice
                }
                else L.Box(trav, mid + Vector3.up * (y0 + h / 2), new Vector3(len + 0.2f, h, 3f), false, yaw);               // attic storey
            }
            // stepped seating (cavea)
            for (int k = 0; k < 6; k++)
            {
                float s = Mathf.Lerp(0.58f, 0.93f, k / 5f), y = 4 + k * 5.5f;
                Vector3 sa = E(t0, s), sb = E(t1, s);
                L.Box(travDark, (sa + sb) / 2 + Vector3.up * y / 2, new Vector3(Vector3.Distance(sa, sb) + 0.3f, y, 6.5f), true, yaw);
            }
        }
        L.Sph(sand, new Vector3(0, 0.05f, 0), new Vector3(A * 1.1f, 0.1f, B * 0.85f));           // arena floor
        // Arch of Constantine next door
        L.Box(trav, new Vector3(-30, 10.5f, -135), new Vector3(26, 21, 7.4f));
        L.Box(travDark, new Vector3(-30, 6, -135), new Vector3(6.5f, 11.5f, 7.6f), false);
        return 100;
    }

    // ---------------- Sydney ----------------
    static float Opera(LK L, CityBuilder cb)
    {
        var tile = cb.M(new Color(0.97f, 0.96f, 0.92f), 0.75f);
        var granite = cb.M(new Color(0.72f, 0.58f, 0.48f), 0.15f);
        var water = cb.M(new Color(0.12f, 0.32f, 0.45f), 0.95f);
        var steel = cb.M(new Color(0.45f, 0.48f, 0.5f), 0.4f, 0.7f);
        L.Box(granite, new Vector3(0, 3, 0), new Vector3(120, 6, 190));
        L.Box(granite, new Vector3(0, 1.5f, -110), new Vector3(90, 3, 40));          // the grand steps
        // two rows of shell "sails" leaning north, plus the small restaurant shells
        foreach (var (x, n, s) in new[] { (-24f, 4, 1f), (24f, 4, 0.82f), (0f, 2, 0.45f) })
            for (int i = 0; i < n; i++)
            {
                float k = (1f - i * 0.17f) * s; float z = (x == 0 ? -75 : 55) - i * 30 * s;
                L.Sph(tile, new Vector3(x, 6, z), new Vector3(36 * k, 120 * k, 52 * k), false, new Vector3(-28, 0, 0));
                L.Sph(tile, new Vector3(x, 6, z - 6 * k), new Vector3(30 * k, 96 * k, 44 * k), false, new Vector3(28, 180, 0));
            }
        // harbour all around the point
        L.Box(water, new Vector3(0, 0.04f, 260), new Vector3(900, 0.08f, 300), false);
        L.Box(water, new Vector3(260, 0.04f, 0), new Vector3(300, 0.08f, 500), false);
        L.Box(water, new Vector3(-270, 0.04f, 120), new Vector3(300, 0.08f, 300), false);
        // Harbour Bridge to the west
        Vector3 b0 = new(-330, 0, 120), b1 = new(-120, 0, 360); Vector3 dir = (b1 - b0).normalized, side = Vector3.Cross(Vector3.up, dir) * 12;
        Vector3 prev = b0, prevB = b0;
        for (int s = 0; s <= 24; s++)
        {
            float u = s / 24f; Vector3 bp = Vector3.Lerp(b0, b1, u);
            Vector3 arch = bp + Vector3.up * (12 + Mathf.Sin(u * Mathf.PI) * 120);
            Vector3 deck = bp + Vector3.up * 50;
            if (s > 0) { L.Beam(steel, prev + side, arch + side, 3); L.Beam(steel, prev - side, arch - side, 3); L.Beam(steel, prevB, deck, 3); }
            if (arch.y > deck.y) { L.Beam(steel, arch + side, deck + side, 0.8f); L.Beam(steel, arch - side, deck - side, 0.8f); }
            prev = arch; prevB = deck;
        }
        foreach (var e in new[] { b0, b1 }) { L.Box(granite, e + Vector3.up * 45 + side * 1.2f, new Vector3(14, 90, 14), false); L.Box(granite, e + Vector3.up * 45 - side * 1.2f, new Vector3(14, 90, 14), false); }
        L.Box(steel, Vector3.Lerp(b0, b1, 0.5f) + Vector3.up * 50, new Vector3(30, 2, Vector3.Distance(b0, b1) + 60), false, Mathf.Atan2(dir.x, dir.z) * Mathf.Rad2Deg);
        return 110;
    }

    // ---------------- New York / Tokyo: screens everywhere ----------------
    static float Billboards(LK L, CityBuilder cb, LocationData d, Vector3 p, bool ballTower)
    {
        var mats = new[] { cb.Glow(new Color(1f, 0.2f, 0.25f), 2.2f), cb.Glow(new Color(0.15f, 0.55f, 1f), 2.2f), cb.Glow(new Color(1f, 0.85f, 0.2f), 2f),
                           cb.Glow(new Color(0.2f, 1f, 0.5f), 1.8f), cb.Glow(new Color(1f, 0.4f, 0.9f), 2f), cb.Glow(new Color(1f, 1f, 1f), 1.6f) };
        var frame = cb.M(new Color(0.12f, 0.12f, 0.13f), 0.4f, 0.5f);
        int n = 0;
        foreach (var b in d.buildings)
        {
            var poly = CityBuilder.Pts(b.p, 0); if (poly.Count < 3) continue;
            Vector3 c = CityBuilder.Centroid(poly); if (Vector3.Distance(c, p) > 110 || b.h < 12) continue;
            for (int i = 0; i < poly.Count && n < 220; i++)
            {
                Vector3 a = poly[i], e = poly[(i + 1) % poly.Count]; float len = Vector3.Distance(a, e); if (len < 9) continue;
                Vector3 mid = (a + e) / 2, dir = (e - a) / len, nrm = new Vector3(dir.z, 0, -dir.x);
                if (Vector3.Dot(nrm, mid - c) < 0) nrm = -nrm;
                if (Vector3.Distance(mid, p) > Vector3.Distance(c, p) + 3) continue;      // only faces looking toward the square
                float h = Mathf.Min(b.h - 3, Random.Range(9f, 22f)); float y = Random.Range(5f, Mathf.Max(6f, b.h - h - 1));
                float w = len * Random.Range(0.55f, 0.85f); float yaw = Mathf.Atan2(nrm.x, nrm.z) * Mathf.Rad2Deg;
                L.k.Add(Kit.Cube, frame, mid + nrm * 0.35f + Vector3.up * (y + h / 2), Quaternion.Euler(0, yaw, 0), new Vector3(w + 0.6f, h + 0.6f, 0.5f));
                L.k.Add(Kit.Cube, mats[Random.Range(0, mats.Length)], mid + nrm * 0.62f + Vector3.up * (y + h / 2), Quaternion.Euler(0, yaw, 0), new Vector3(w, h, 0.1f));
                n++;
            }
        }
        if (ballTower)
        {
            L.Box(frame, new Vector3(0, 55, 0), new Vector3(18, 110, 14));
            for (int i = 0; i < 6; i++) L.Box(mats[i], new Vector3(0, 20 + i * 14, -7.3f), new Vector3(16, 12, 0.3f), false);
            L.Col(frame, new Vector3(0, 110, 0), 0.4f, 12, false);
            L.Sph(cb.Glow(new Color(0.9f, 0.95f, 1f), 2.5f), new Vector3(0, 122, 0), Vector3.one * 3.6f);        // the New Year ball
            return 12;
        }
        return 0;
    }

    static float Shibuya(LK L, CityBuilder cb, LocationData d, Vector3 p)
    {
        Billboards(L, cb, d, p, false);
        var white = cb.M(new Color(0.95f, 0.95f, 0.95f), 0.3f);
        var bronze = cb.M(new Color(0.32f, 0.26f, 0.18f), 0.5f, 0.7f);
        // the scramble: four zebra crossings around the square plus the two diagonals
        for (int arm = 0; arm < 4; arm++)
        {
            var q = Quaternion.Euler(0, arm * 90, 0);
            for (int s = -7; s <= 7; s++) L.k.Add(Kit.Cube, white, p + q * new Vector3(s * 1.1f, 0.05f, 16), q, new Vector3(0.5f, 0.02f, 5));
        }
        foreach (float a in new[] { 45f, 135f })
        {
            var q = Quaternion.Euler(0, a, 0);
            for (int s = -14; s <= 14; s++) L.k.Add(Kit.Cube, white, p + q * new Vector3(0, 0.05f, s * 1.1f), q, new Vector3(5, 0.02f, 0.5f));
        }
        // Hachiko the loyal dog, on a plinth
        Vector3 h = p + new Vector3(-30, 0, 18);
        L.k.Add(Kit.Cube, cb.M(new Color(0.5f, 0.5f, 0.5f)), h + Vector3.up * 0.6f, Quaternion.identity, new Vector3(1.6f, 1.2f, 2.2f), true);
        L.k.Add(Kit.Cube, bronze, h + new Vector3(0, 1.6f, 0), Quaternion.identity, new Vector3(0.5f, 0.6f, 1.2f));
        L.k.Add(Kit.Cube, bronze, h + new Vector3(0, 2.1f, 0.55f), Quaternion.identity, new Vector3(0.4f, 0.45f, 0.4f));
        foreach (var o in new[] { new Vector3(-0.15f, 1.35f, 0.4f), new Vector3(0.15f, 1.35f, 0.4f), new Vector3(0, 1.35f, -0.45f) })
            L.k.Add(Kit.Cube, bronze, h + o, Quaternion.identity, new Vector3(0.14f, 0.5f, 0.14f));
        return 0;
    }

    // ---------------- London ----------------
    static float ClockTower(LK L, CityBuilder cb, float H, float W)
    {
        var stone = cb.M(new Color(0.8f, 0.7f, 0.48f), 0.2f);
        var roof = cb.M(new Color(0.22f, 0.27f, 0.3f), 0.4f, 0.5f);
        var gold = cb.M(new Color(0.9f, 0.72f, 0.3f), 0.8f, 0.9f);
        var face = cb.Glow(new Color(1f, 0.97f, 0.88f), 0.9f);
        var black = cb.M(new Color(0.05f, 0.05f, 0.05f));
        L.Box(stone, new Vector3(0, H * 0.29f, 0), new Vector3(W, H * 0.58f, W));
        for (int i = 0; i < 4; i++)
        {
            var q = Quaternion.Euler(0, i * 90, 0);
            for (float y = 4; y < H * 0.56f; y += 7) L.Box(stone, q * new Vector3(0, y, W / 2 + 0.2f), new Vector3(W * 0.8f, 0.5f, 0.4f), false, i * 90);
            for (int s = -2; s <= 2; s++) L.Box(stone, q * new Vector3(s * W * 0.18f, H * 0.29f, W / 2 + 0.15f), new Vector3(0.5f, H * 0.56f, 0.3f), false, i * 90);
        }
        L.Box(stone, new Vector3(0, H * 0.64f, 0), new Vector3(W * 1.15f, H * 0.12f, W * 1.15f));
        for (int i = 0; i < 4; i++)
        {
            var q = Quaternion.Euler(0, i * 90, 0); Vector3 c = q * new Vector3(0, H * 0.64f, W * 0.58f + 0.15f);
            L.k.Add(Kit.Cyl, gold, L.P(c), q * Quaternion.Euler(90, 0, 0), new Vector3(W * 0.82f, 0.15f, W * 0.82f));
            L.k.Add(Kit.Cyl, face, L.P(c + q * Vector3.forward * 0.12f), q * Quaternion.Euler(90, 0, 0), new Vector3(W * 0.72f, 0.12f, W * 0.72f));
            L.k.Add(Kit.Cube, black, L.P(c + q * new Vector3(0, W * 0.12f, 0.3f)), q, new Vector3(0.3f, W * 0.26f, 0.1f));
            L.k.Add(Kit.Cube, black, L.P(c + q * new Vector3(W * 0.08f, 0.05f, 0.3f)), q * Quaternion.Euler(0, 0, 60), new Vector3(0.3f, W * 0.2f, 0.1f));
        }
        L.Box(stone, new Vector3(0, H * 0.75f, 0), new Vector3(W, H * 0.1f, W));
        L.Pyr(roof, new Vector3(0, H * 0.8f, 0), W * 1.02f, H * 0.18f, W * 1.02f);
        L.Col(gold, new Vector3(0, H * 0.97f, 0), 0.2f, H * 0.04f, false);
        foreach (var c in new[] { new Vector3(-1, 0, -1), new Vector3(1, 0, -1), new Vector3(-1, 0, 1), new Vector3(1, 0, 1) })
            L.Pyr(roof, c * W * 0.55f + Vector3.up * H * 0.7f, 1.6f, H * 0.1f, 1.6f);
        return W * 0.9f;
    }

    // ---------------- Dubai ----------------
    static float Burj(LK L, CityBuilder cb, float H, float W)
    {
        var glass = cb.M(new Color(0.6f, 0.68f, 0.76f), 0.92f, 0.6f);
        var water = cb.M(new Color(0.15f, 0.38f, 0.5f), 0.95f);
        const int T = 27; float top = H * 0.72f;
        for (int i = 0; i < T; i++)
        {
            float f = i / (float)T, y0 = f * top, h = top / T + 0.2f;
            for (int w = 0; w < 3; w++)
            {
                float len = Mathf.Lerp(W * 1.1f, 6, Mathf.Pow(f + (w * 0.33f / T), 0.9f)) * (1 - ((i + w) % 3 == 0 ? 0.08f : 0));
                var q = Quaternion.Euler(0, w * 120, 0);
                L.Box(glass, q * new Vector3(0, y0 + h / 2, len / 2), new Vector3(Mathf.Lerp(W * 0.36f, 5, f), h, len), i < 2, w * 120);
            }
            L.Col(glass, new Vector3(0, y0, 0), Mathf.Lerp(W * 0.22f, 4, f), h, i < 2);
        }
        for (int i = 0; i < 10; i++) L.Col(glass, new Vector3(0, top + i * (H - top) / 10, 0), Mathf.Lerp(3.5f, 0.4f, i / 10f), (H - top) / 10 + 0.1f, false);
        L.Box(water, new Vector3(0, 0.08f, -150), new Vector3(220, 0.1f, 90), false);         // the fountain lake
        return W;
    }

    // ---------------- Delhi / Mumbai ----------------
    static float Arch(LK L, CityBuilder cb, float H, float W, float D, bool mumbai)
    {
        var st = mumbai ? cb.M(new Color(0.82f, 0.7f, 0.52f), 0.15f) : cb.M(new Color(0.84f, 0.62f, 0.46f), 0.15f);
        float pier = W * 0.3f, open = W - pier * 2, archTop = H * 0.62f;
        L.Box(st, new Vector3(-(open / 2 + pier / 2), archTop / 2, 0), new Vector3(pier, archTop, D));
        L.Box(st, new Vector3(open / 2 + pier / 2, archTop / 2, 0), new Vector3(pier, archTop, D));
        L.Box(st, new Vector3(0, (archTop + H * 0.85f) / 2, 0), new Vector3(W, H * 0.85f - archTop, D));
        for (int s = 1; s < 12; s++)    // rounded arch soffit
        {
            float a = s / 12f * Mathf.PI; float x = Mathf.Cos(a) * open / 2, y = archTop - open / 2 + Mathf.Sin(a) * open / 2;
            float x2 = Mathf.Cos(a - Mathf.PI / 12) * open / 2;
            L.Box(st, new Vector3((x + x2) / 2, (y + archTop) / 2 + 0.5f, 0), new Vector3(Mathf.Abs(x2 - x) + 0.3f, archTop - y + 1, D), false);
        }
        L.Box(st, new Vector3(0, H * 0.9f, 0), new Vector3(W * 0.85f, H * 0.1f, D * 0.9f));
        if (mumbai)
        {
            foreach (float x in new[] { -W / 2 + 2, W / 2 - 2 }) foreach (float z in new[] { -D / 2 + 2, D / 2 - 2 })
                { L.Col(st, new Vector3(x, H * 0.85f, z), 1.6f, 4); L.Sph(st, new Vector3(x, H * 0.85f + 5, z), Vector3.one * 3.6f); }
            L.Sph(st, new Vector3(0, H * 0.95f, 0), new Vector3(10, 7, 10));
            L.Box(cb.M(new Color(0.15f, 0.36f, 0.42f), 0.95f), new Vector3(0, 0.05f, 140), new Vector3(900, 0.1f, 220), false);   // Arabian Sea
        }
        else
        {
            L.Sph(st, new Vector3(0, H, 0), new Vector3(W * 0.35f, 4, D * 0.6f));
            L.Box(cb.M(new Color(0.5f, 0.66f, 0.38f), 0.05f), new Vector3(0, 0.03f, -230), new Vector3(140, 0.05f, 360), false);  // Kartavya Path lawns
        }
        return Mathf.Max(W, D) * 0.75f;
    }

    // ---------------- Berlin ----------------
    static float Brandenburg(LK L, CityBuilder cb, float H, float W, float D)
    {
        var st = cb.M(new Color(0.84f, 0.8f, 0.72f), 0.15f);
        var bronze = cb.M(new Color(0.28f, 0.42f, 0.36f), 0.5f, 0.6f);
        L.Box(st, new Vector3(0, 0.5f, 0), new Vector3(W, 1, D));
        float colH = 14.5f;
        for (int i = 0; i < 6; i++)
        {
            float x = Mathf.Lerp(-W * 0.38f, W * 0.38f, i / 5f);
            foreach (float z in new[] { -D * 0.32f, D * 0.32f }) L.Col(st, new Vector3(x, 1, z), 0.9f, colH);
            L.Box(st, new Vector3(x, 1 + colH / 2, 0), new Vector3(1.6f, colH, D * 0.5f));      // wall between column pairs
        }
        L.Box(st, new Vector3(0, colH + 2.5f, 0), new Vector3(W * 0.84f, 3, D));
        L.Box(st, new Vector3(0, colH + 6, 0), new Vector3(W * 0.5f, 4, D * 0.8f));
        // quadriga: chariot + four horses + Victoria
        L.Box(bronze, new Vector3(0, colH + 9, 0), new Vector3(3, 2.5f, 2.5f), false);
        for (int i = 0; i < 4; i++) L.Box(bronze, new Vector3(-4.5f + i * 3, colH + 9.5f, -3.5f), new Vector3(1.1f, 2.8f, 3.6f), false);
        L.Col(bronze, new Vector3(0, colH + 10, 0.8f), 0.6f, 4.5f, false);
        foreach (float x in new[] { -W * 0.5f - 6, W * 0.5f + 6 }) L.Box(st, new Vector3(x, 6, 0), new Vector3(10, 12, D * 1.6f));
        return W * 0.6f;
    }

    // ---------------- Moscow ----------------
    static float StBasil(LK L, CityBuilder cb)
    {
        var brick = cb.M(new Color(0.62f, 0.2f, 0.16f), 0.2f);
        var white = cb.M(new Color(0.93f, 0.9f, 0.84f), 0.25f);
        var gold = cb.M(new Color(0.95f, 0.75f, 0.3f), 0.85f, 0.9f);
        var domes = new[] { cb.M(new Color(0.15f, 0.55f, 0.35f), 0.6f), cb.M(new Color(0.85f, 0.65f, 0.15f), 0.7f), cb.M(new Color(0.2f, 0.4f, 0.75f), 0.6f),
                            cb.M(new Color(0.85f, 0.2f, 0.2f), 0.6f), cb.M(new Color(0.95f, 0.55f, 0.15f), 0.6f) };
        L.Box(brick, new Vector3(0, 4, 0), new Vector3(44, 8, 44));
        L.Col(brick, new Vector3(0, 8, 0), 6.5f, 26); L.Cone(white, new Vector3(0, 34, 0), 6.2f, 14); L.Onion(gold, new Vector3(0, 47, 0), 2.2f, gold);
        for (int i = 0; i < 8; i++)
        {
            bool big = i % 2 == 0; float rr = big ? 15 : 12; var c = Quaternion.Euler(0, i * 45, 0) * new Vector3(0, 8, rr);
            float h = big ? 22 : 15;
            L.Col(big ? brick : white, c, big ? 4.2f : 3.2f, h); L.Col(white, c + Vector3.up * h, big ? 3.6f : 2.8f, 2);
            L.Onion(domes[i % domes.Length], c + Vector3.up * (h + 2), big ? 4.2f : 3.2f, gold);
        }
        // Kremlin wall and Spasskaya Tower to the west
        var red = cb.M(new Color(0.6f, 0.18f, 0.14f), 0.15f);
        L.Box(red, new Vector3(-110, 9, 0), new Vector3(6, 18, 420));
        for (float z = -205; z <= 205; z += 4) L.Box(red, new Vector3(-110, 19.5f, z), new Vector3(6.4f, 3, 2), false);
        L.Box(red, new Vector3(-110, 25, -60), new Vector3(16, 50, 16));
        L.Pyr(cb.M(new Color(0.2f, 0.45f, 0.3f), 0.5f), new Vector3(-110, 50, -60), 12, 20, 12);
        L.Sph(cb.Glow(new Color(1f, 0.1f, 0.1f), 2.5f), new Vector3(-110, 72, -60), Vector3.one * 3);          // the red star
        return 30;
    }

    // ---------------- Istanbul ----------------
    static float HagiaSophia(LK L, CityBuilder cb, float H, float W)
    {
        var pink = cb.M(new Color(0.86f, 0.66f, 0.56f), 0.15f);
        var lead = cb.M(new Color(0.52f, 0.55f, 0.58f), 0.4f, 0.4f);
        L.Box(pink, new Vector3(0, 12, 0), new Vector3(W, 24, W * 0.95f));
        L.Box(pink, new Vector3(0, 30, 0), new Vector3(W * 0.55f, 12, W * 0.55f));
        L.Col(pink, new Vector3(0, 36, 0), 17, 5);
        L.Sph(lead, new Vector3(0, 41, 0), new Vector3(34, 26, 34));
        foreach (float z in new[] { -17f, 17f }) L.Sph(lead, new Vector3(0, 30, z), new Vector3(28, 20, 28));
        foreach (float x in new[] { -W / 2 - 4, W / 2 + 4 }) foreach (float z in new[] { -W / 2 + 6, 0, W / 2 - 6 }) L.Box(pink, new Vector3(x, 12, z), new Vector3(8, 24, 8));
        foreach (var c in new[] { new Vector3(-W / 2 - 6, 0, -W / 2 - 6), new Vector3(W / 2 + 6, 0, -W / 2 - 6), new Vector3(-W / 2 - 6, 0, W / 2 + 6), new Vector3(W / 2 + 6, 0, W / 2 + 6) })
        {
            L.Col(pink, c, 2.2f, 52); L.Col(pink, c + Vector3.up * 40, 3.2f, 1, false); L.Cone(lead, c + Vector3.up * 52, 2.2f, 12);
        }
        return W * 0.75f;
    }

    // ---------------- Barcelona ----------------
    static float Sagrada(LK L, CityBuilder cb, float H)
    {
        var st = cb.M(new Color(0.78f, 0.7f, 0.58f), 0.15f);
        var colour = new[] { cb.M(new Color(0.85f, 0.3f, 0.25f), 0.6f), cb.M(new Color(0.95f, 0.75f, 0.2f), 0.6f), cb.M(new Color(0.9f, 0.9f, 0.9f), 0.6f) };
        var yellow = cb.M(new Color(0.95f, 0.75f, 0.1f), 0.4f, 0.4f);
        L.Box(st, new Vector3(0, 22, 0), new Vector3(60, 44, 90));
        void Spire(Vector3 b, float h, float r)
        {
            int seg = 8;
            for (int i = 0; i < seg; i++) L.Col(st, b + Vector3.up * (i * h / seg), Mathf.Lerp(r, r * 0.35f, i / (float)seg), h / seg + 0.1f, i == 0);
            L.Cone(st, b + Vector3.up * h, r * 0.35f, h * 0.12f);
            L.Sph(colour[Mathf.Abs((int)(b.x + b.z)) % 3], b + Vector3.up * (h * 1.12f), Vector3.one * r * 0.9f);
        }
        foreach (float z in new[] { -46f, 46f }) foreach (float x in new[] { -13f, -4.5f, 4.5f, 13f }) Spire(new Vector3(x, 0, z), Mathf.Abs(x) < 6 ? 107 : 98, 4.2f);
        Spire(Vector3.zero, H * 0.88f, 9);
        foreach (var c in new[] { new Vector3(-12, 0, -12), new Vector3(12, 0, -12), new Vector3(-12, 0, 12), new Vector3(12, 0, 12) }) Spire(c, 120, 6);
        Spire(new Vector3(0, 0, 26), 125, 6.5f);
        // construction cranes: it's famously still being built
        foreach (var c in new[] { new Vector3(-40, 0, 30), new Vector3(38, 0, -28) })
        {
            L.Box(yellow, c + Vector3.up * 70, new Vector3(2.4f, 140, 2.4f));
            L.Box(yellow, c + new Vector3(15, 140, 0), new Vector3(60, 2.2f, 2.2f), false);
            L.Box(cb.M(new Color(0.3f, 0.3f, 0.3f)), c + new Vector3(-12, 138, 0), new Vector3(6, 4, 4), false);
        }
        return 55;
    }

    // ---------------- Singapore ----------------
    static float MarinaBay(LK L, CityBuilder cb)
    {
        var glass = cb.M(new Color(0.62f, 0.7f, 0.76f), 0.9f, 0.5f);
        var white = cb.M(new Color(0.92f, 0.92f, 0.9f), 0.5f);
        var water = cb.M(new Color(0.15f, 0.4f, 0.48f), 0.95f);
        var tree = cb.M(new Color(0.2f, 0.45f, 0.25f), 0.1f);
        for (int t = -1; t <= 1; t++)
        {
            float x = t * 72;
            L.Box(glass, new Vector3(x - 9, 97, 0), new Vector3(20, 194, 56));
            L.Box(glass, new Vector3(x + 11, 92, 0), new Vector3(18, 184, 56), true, 0);
            L.Box(white, new Vector3(x + 1, 96, 0), new Vector3(3, 192, 57), false);
        }
        L.Box(white, new Vector3(30, 199, 0), new Vector3(340, 6, 38), false);                         // SkyPark "ship"
        L.Box(water, new Vector3(-10, 202.3f, -10), new Vector3(150, 0.6f, 10), false);                // infinity pool
        for (float x = -120; x < 190; x += 9) L.Sph(tree, new Vector3(x, 204, 8), new Vector3(5, 4, 5));
        L.Box(white, new Vector3(0, 6, -50), new Vector3(240, 12, 40));                                // podium mall
        L.Box(water, new Vector3(0, 0.05f, 210), new Vector3(900, 0.1f, 320), false);                 // the bay
        // ArtScience museum lotus
        for (int i = 0; i < 10; i++)
        {
            var q = Quaternion.Euler(0, i * 36 - 90, 0);
            L.k.Add(Kit.Sphere, white, L.P(new Vector3(-170, 18, 110) + q * new Vector3(0, 0, 9)), q * Quaternion.Euler(-35, 0, 0), new Vector3(6, 30, 14));
        }
        return 150;
    }

    // ---------------- Beijing ----------------
    static float Tiananmen(LK L, CityBuilder cb, float W, float H)
    {
        var red = cb.M(new Color(0.66f, 0.15f, 0.12f), 0.2f);
        var roof = cb.M(new Color(0.9f, 0.68f, 0.18f), 0.55f);
        var dark = cb.M(new Color(0.15f, 0.08f, 0.06f));
        var stone = cb.M(new Color(0.85f, 0.83f, 0.78f), 0.2f);
        L.Box(red, new Vector3(0, 6.5f, 0), new Vector3(W * 1.8f, 13, 40));
        for (int i = -2; i <= 2; i++) L.Box(dark, new Vector3(i * 12, 4, -20.1f), new Vector3(i == 0 ? 6 : 4.5f, i == 0 ? 8 : 6.5f, 0.4f), false);
        L.Box(cb.M(new Color(0.2f, 0.25f, 0.3f)), new Vector3(0, 9.5f, -20.2f), new Vector3(5, 6.4f, 0.3f), false);   // portrait frame
        L.Box(stone, new Vector3(0, 13.6f, 0), new Vector3(W, 1.2f, 30));
        for (int i = 0; i < 9; i++) foreach (float z in new[] { -12f, 12f }) L.Col(red, new Vector3(-W * 0.42f + i * W * 0.105f, 14.2f, z), 0.6f, 8, false);
        L.Box(red, new Vector3(0, 18, 0), new Vector3(W * 0.82f, 8, 20), false);
        L.Pyr(roof, new Vector3(0, 22, 0), W * 1.08f, 4.5f, 36);
        L.Box(red, new Vector3(0, 27, 0), new Vector3(W * 0.7f, 3, 18), false);
        L.Pyr(roof, new Vector3(0, 28.5f, 0), W * 0.9f, 6.5f, 26);
        L.Box(stone, new Vector3(0, 0.05f, -200), new Vector3(300, 0.1f, 320), false);        // the great square
        L.Col(stone, new Vector3(0, 0, -200), 2.5f, 38);                                         // monument
        return W * 0.95f;
    }

    // ---------------- Giza ----------------
    static float Giza(LK L, CityBuilder cb, float H, float W)
    {
        var lime = cb.M(new Color(0.84f, 0.72f, 0.52f), 0.08f);
        var lime2 = cb.M(new Color(0.8f, 0.68f, 0.5f), 0.08f);
        L.Pyr(lime, Vector3.zero, W, H, W, true);
        for (float y = 3; y < H; y += 6) { float s = W * (1 - y / H); L.Box(lime2, new Vector3(0, y, 0), new Vector3(s + 0.4f, 0.25f, s + 0.4f), false); }
        L.Pyr(lime, new Vector3(-250, 0, -290), 215, 136, 215, true);
        L.Pyr(cb.M(new Color(0.95f, 0.88f, 0.75f), 0.15f), new Vector3(-250, 126, -290), 19.6f, 10, 19.6f);   // Khafre's casing cap
        L.Pyr(lime, new Vector3(-150, 0, -420), 102, 62, 102, true);
        // Great Sphinx
        Vector3 s0 = new(120, 0, -330);
        L.Box(lime2, s0 + new Vector3(0, 6, 0), new Vector3(14, 12, 57));
        L.Box(lime2, s0 + new Vector3(0, 14, -24), new Vector3(10, 10, 9));
        L.Box(lime2, s0 + new Vector3(0, 2.5f, -34), new Vector3(10, 5, 14));
        return W * 0.75f;
    }

    // ---------------- Kuala Lumpur ----------------
    static float Petronas(LK L, CityBuilder cb, float H, float W)
    {
        var steel = cb.M(new Color(0.78f, 0.8f, 0.83f), 0.9f, 0.85f);
        foreach (float x in new[] { -29f, 29f })
        {
            float[] cut = { 0, 0.6f, 0.73f, 0.82f, 0.87f, 0.9f }; float[] rad = { 1, 0.9f, 0.78f, 0.64f, 0.5f, 0.3f };
            for (int i = 0; i < cut.Length - 1; i++)
            {
                float y0 = cut[i] * H * 0.84f, y1 = cut[i + 1] * H * 0.84f;
                L.Col(steel, new Vector3(x, y0, 0), W / 2 * rad[i], y1 - y0 + 0.2f, i == 0);
                for (int k = 0; k < 8; k++) L.Box(steel, Quaternion.Euler(0, k * 45 + 22.5f, 0) * new Vector3(0, 0, W / 2 * rad[i]) + new Vector3(x, (y0 + y1) / 2, 0), new Vector3(W * 0.22f * rad[i], y1 - y0, 3), i == 0, k * 45 + 22.5f);
            }
            L.Col(steel, new Vector3(x, H * 0.756f, 0), 1.6f, H * 0.244f, false);
            for (int k = 0; k < 6; k++) L.Col(steel, new Vector3(x, H * 0.78f + k * 9, 0), 2.6f - k * 0.3f, 1.2f, false);
        }
        L.Box(steel, new Vector3(0, 172, 0), new Vector3(58, 9, 8), false);                       // sky bridge
        L.Beam(steel, new Vector3(-8, 168, 0), new Vector3(-26, 120, 0), 1.2f); L.Beam(steel, new Vector3(8, 168, 0), new Vector3(26, 120, 0), 1.2f);
        L.Box(cb.M(new Color(0.4f, 0.6f, 0.35f), 0.05f), new Vector3(0, 0.03f, -170), new Vector3(220, 0.05f, 200), false); // KLCC park
        return 70;
    }
}
