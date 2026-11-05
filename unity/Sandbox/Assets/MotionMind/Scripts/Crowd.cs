using System.Collections.Generic;
using System.Linq;
using UnityEngine;

/// Living city: realistic Rocketbox people going about their day. Some walk the pavements between real street
/// points, others stand in groups talking, check their phones, drink coffee, sit, dance or clap near the landmark.
/// Animations are the real Rocketbox motion-capture clips, and walkers move at the clip's own speed (no sliding).
/// Only the nearest people animate every frame; far ones are culled, so it stays fast on phones.
public class Crowd : MonoBehaviour
{
    public GameObject[] people;                 // Rocketbox avatar prefabs (male + female)
    public RuntimeAnimatorController[] maleCtl, femaleCtl;   // per activity: 0 = walk, 1.. = idle activities
    public float[] walkSpeed = { 1.2f, 1.2f };  // measured from the walk clips (m/s) for [male, female]
    public int walkers = 28, standers = 22;
    readonly List<Walker> walking = new();
    Transform hero;

    class Walker { public Transform t; public List<Vector3> path; public int i; public float speed; public Animator a; }

    public void Populate(CityBuilder city, Transform heroT, int seed)
    {
        foreach (Transform c in transform) Destroy(c.gameObject);
        walking.Clear(); hero = heroT;
        if (people == null || people.Length == 0 || city.walkPaths.Count == 0) return;
        var rng = new System.Random(seed);
        var paths = city.walkPaths.Where(p => p.Count >= 2).ToList();

        // ---- walkers on pavements ----
        for (int n = 0; n < walkers && paths.Count > 0; n++)
        {
            var path = paths[rng.Next(paths.Count)];
            if (rng.Next(2) == 0) { path = new List<Vector3>(path); path.Reverse(); }
            int i = rng.Next(path.Count - 1);
            var (go, male) = Spawn(rng, path[i], 0);
            if (!go) continue;
            walking.Add(new Walker { t = go.transform, path = path, i = i + 1, speed = walkSpeed[male ? 0 : 1] * (0.92f + (float)rng.NextDouble() * 0.16f), a = go.GetComponent<Animator>() });
        }

        // ---- groups and individuals doing things near the landmark and on squares ----
        var spots = city.roadPoints.Where(p => { float d = Vector3.Distance(p, city.landmarkPos); return d > city.landmarkRadius + 6 && d < city.landmarkRadius + 80; })
                                   .OrderBy(_ => rng.Next()).Take(standers).ToList();
        foreach (var s in spots)
        {
            int groupSize = rng.Next(100) < 45 ? rng.Next(2, 4) : 1;
            int activity = groupSize > 1 ? (rng.Next(2) == 0 ? 2 : 3) : 1 + rng.Next(maleCtl.Length - 1);   // groups talk/listen
            Vector3 centre = s + new Vector3((float)rng.NextDouble() * 3 - 1.5f, 0, (float)rng.NextDouble() * 3 - 1.5f);
            for (int g = 0; g < groupSize; g++)
            {
                float ang = g * Mathf.PI * 2 / groupSize + (float)rng.NextDouble() * 0.4f;
                Vector3 p = groupSize > 1 ? centre + new Vector3(Mathf.Cos(ang), 0, Mathf.Sin(ang)) * 0.75f : centre;
                if (!CityBuilder.IsOpenGround(p)) continue;
                var (go, _) = Spawn(rng, p, groupSize > 1 ? (g % 2 == 0 ? 2 : 3) : activity);
                if (!go) continue;
                Vector3 look = groupSize > 1 ? centre - p : Random.insideUnitSphere; look.y = 0;
                if (look.sqrMagnitude > 0.01f) go.transform.rotation = Quaternion.LookRotation(look);
                go.GetComponent<Animator>().Update(Random.Range(0f, 5f));        // desync so they don't move in unison
            }
        }
    }

    (GameObject, bool) Spawn(System.Random rng, Vector3 p, int activity)
    {
        var prefab = people[rng.Next(people.Length)];
        bool male = prefab.name.StartsWith("Male");
        var ctl = male ? maleCtl : femaleCtl;
        if (activity >= ctl.Length || !ctl[activity]) activity = 0;
        var go = Instantiate(prefab, p, Quaternion.Euler(0, rng.Next(360), 0), transform);
        go.name = (activity == 0 ? "Walker " : "Local ") + prefab.name;
        var a = go.GetComponent<Animator>(); if (!a) a = go.AddComponent<Animator>();
        a.runtimeAnimatorController = ctl[activity]; a.applyRootMotion = false;
        a.cullingMode = AnimatorCullingMode.CullCompletely;         // off-screen people cost nothing
        foreach (var r in go.GetComponentsInChildren<SkinnedMeshRenderer>()) { r.updateWhenOffscreen = false; r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.On; }
        var col = go.AddComponent<CapsuleCollider>(); col.height = 1.7f; col.radius = 0.25f; col.center = new Vector3(0, 0.85f, 0);
        return (go, male);
    }

    void Update()
    {
        float dt = Time.deltaTime;
        foreach (var w in walking)
        {
            if (!w.t) continue;
            Vector3 target = w.path[w.i], d = target - w.t.position; d.y = 0;
            // step aside for the player instead of walking through her
            if (hero)
            {
                Vector3 h = hero.position - w.t.position; h.y = 0;
                if (h.magnitude < 1.4f && Vector3.Dot(h, d) > 0) d += Vector3.Cross(Vector3.up, h.normalized) * 1.5f;
            }
            if (d.magnitude < 0.4f)
            {
                w.i++;
                if (w.i >= w.path.Count) { w.path.Reverse(); w.i = 1; }       // turn around at the end of the street
                continue;
            }
            Vector3 step = d.normalized * w.speed * dt;
            w.t.position += step;
            w.t.rotation = Quaternion.RotateTowards(w.t.rotation, Quaternion.LookRotation(d), 240 * dt);
        }
    }
}
