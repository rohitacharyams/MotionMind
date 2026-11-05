using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.EventSystems;

/// MotionMind > Build Palace Level. A Prince-of-Persia style run through a sandstone palace:
/// vault -> gap jump -> ledge climb -> shimmy -> wall-run -> spikes -> blades -> crumbling floor -> timed gate -> golden door.
/// Headless: Unity.exe -batchmode -projectPath unity/Sandbox -executeMethod PalaceBuilder.BuildAndroid -quit
public static class PalaceBuilder
{
    const string Gen = "Assets/MotionMind/Generated", Scene = "Assets/MotionMind/Scenes/Palace.unity";
    const string Hero = "Assets/ThirdParty/Rocketbox/Avatars/Adults/Female_Adult_01/Export/Female_Adult_01.fbx";
    static Material stone, floor, dark, gold, metal, wood;
    static GameObject root;

    [MenuItem("MotionMind/Build Palace Level")]
    public static void Build()
    {
        Directory.CreateDirectory(Gen); Directory.CreateDirectory("Assets/MotionMind/Scenes");
        EnsureTag("WallRun");
        var ctrl = BuildAnimator();
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

        // warm desert light, long shadows, haze
        var sun = new GameObject("Sun").AddComponent<Light>();
        sun.type = LightType.Directional; sun.intensity = 1.5f; sun.color = new Color(1f, 0.86f, 0.66f);
        sun.shadows = LightShadows.Soft; sun.transform.rotation = Quaternion.Euler(28, -50, 0);
        RenderSettings.sun = sun;
        var sky = new Material(Shader.Find("Skybox/Procedural")); sky.SetFloat("_SunSize", 0.05f); sky.SetFloat("_AtmosphereThickness", 1.3f);
        sky.SetColor("_SkyTint", new Color(0.55f, 0.6f, 0.72f)); sky.SetColor("_GroundColor", new Color(0.5f, 0.4f, 0.3f));
        AssetDatabase.CreateAsset(sky, $"{Gen}/PalaceSky.mat");
        RenderSettings.skybox = sky; RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Skybox; RenderSettings.ambientIntensity = 1.1f;
        RenderSettings.fog = true; RenderSettings.fogMode = FogMode.Exponential; RenderSettings.fogDensity = 0.012f; RenderSettings.fogColor = new Color(0.86f, 0.74f, 0.58f);
        QualitySettings.shadowDistance = 45;

        stone = Mat("Sandstone", null, 1, new Color(0.88f, 0.76f, 0.58f));
        floor = Mat("PalaceFloor", "path", 0.6f, new Color(0.78f, 0.66f, 0.5f));
        dark = Mat("PitDark", null, 1, new Color(0.08f, 0.06f, 0.05f));
        gold = Mat("Gold", null, 1, new Color(1f, 0.78f, 0.3f)); gold.SetFloat("_Metallic", 1); gold.SetFloat("_Glossiness", 0.75f);
        metal = Mat("Steel", null, 1, new Color(0.7f, 0.72f, 0.75f)); metal.SetFloat("_Metallic", 0.9f); metal.SetFloat("_Glossiness", 0.8f);
        wood = Mat("Wood", "wood", 1, new Color(0.5f, 0.35f, 0.22f));

        root = new GameObject("Palace");
        Box("PitFloor", new Vector3(0, -12, 60), new Vector3(60, 1, 160), dark);
        float z = 0;

        // 1 courtyard + low wall to VAULT
        Slab(ref z, 10); Pillars(z - 10, z);
        Box("VaultWall", new Vector3(0, 0.45f, z - 3), new Vector3(4, 0.9f, 0.5f), stone);
        Sign("Run at the low wall and JUMP to vault", new Vector3(0, 2.2f, z - 6));

        // 2 GAP jump (2.4 m)
        z += 2.4f; Slab(ref z, 6);
        Sign("JUMP across the gap", new Vector3(0, 2.4f, z - 8.6f));

        // 3 tall wall: jump, GRAB the ledge, climb
        var cp1 = Torch(new Vector3(1.5f, 0, z - 2));
        Box("ClimbWall", new Vector3(0, 1.15f, z + 0.5f), new Vector3(4, 2.3f, 1f), stone);
        z += 1f; Raised(ref z, 6, 2.3f);
        Sign("JUMP at the wall - she grabs the ledge. Push forward to climb", new Vector3(0, 2.6f, z - 8));

        // 4 SHIMMY: second wall, but an overhang blocks climbing on the left - hang and move right to climb
        float y = 2.3f;
        var cp1b = Torch(new Vector3(-1.5f, y, z - 2));
        Box("ShimmyWall", new Vector3(0, y + 1.15f, z + 0.5f), new Vector3(5, 2.3f, 1f), stone);
        Box("Overhang", new Vector3(-1.0f, y + 2.3f + 1.2f, z + 0.6f), new Vector3(3f, 1.8f, 1.2f), stone);
        Sign("Grab the ledge, then move RIGHT past the overhang and climb", new Vector3(0, y + 2.6f, z - 4));
        z += 1f; y += 2.3f; Raised(ref z, 5, y);

        // 5 WALL-RUN across a long pit
        var cp2 = Torch(new Vector3(1.5f, y, z - 2));
        var wr = Box("WallRunWall", new Vector3(2.6f, y + 1.5f, z + 4.5f), new Vector3(0.6f, 5f, 9f), stone); wr.tag = "WallRun";
        Carvings(wr.transform.position + Vector3.left * 0.31f, 9);
        Sign("Sprint along the carved wall (keep running) - JUMP to kick off", new Vector3(0, y + 2.4f, z - 3));
        z += 9f; Raised(ref z, 4, y);

        // 6 SPIKES corridor
        var cp3 = Torch(new Vector3(-1.5f, y, z - 2));
        for (int i = 0; i < 4; i++) Spikes(new Vector3(0, y, z + 1.2f + i * 1.6f), i * 0.6f);
        float zs = z; Raised(ref z, 7f, y); z = zs + 7f; Raised(ref z, 3, y);
        Sign("Spikes come up in rhythm. Wait... then go", new Vector3(0, y + 2.4f, z - 11));

        // 7 swinging BLADES
        for (int i = 0; i < 3; i++) Blade(new Vector3(0, y + 4.2f, z + 1.5f + i * 2.2f), i * 1.1f);
        Raised(ref z, 7.5f, y); Raised(ref z, 3, y);

        // 8 CRUMBLING floor over the pit
        var cp4 = Torch(new Vector3(1.5f, y, z - 2));
        for (int i = 0; i < 6; i++) Crumble(new Vector3(i % 2 == 0 ? -0.6f : 0.6f, y - 0.15f, z + 0.8f + i * 1.3f));
        z += 8.3f; Raised(ref z, 6, y);
        Sign("The floor is loose - keep moving!", new Vector3(0, y + 2.4f, z - 15));

        // 9 timed GATE: plate opens it for 6 s
        var gateGo = Box("Gate", new Vector3(0, y + 1.5f, z + 3), new Vector3(4, 3f, 0.25f), metal);
        Box("GateLintel", new Vector3(0, y + 3.6f, z + 3), new Vector3(5, 1.2f, 0.8f), stone);
        Box("GatePostL", new Vector3(-2.4f, y + 1.5f, z + 3), new Vector3(0.8f, 3f, 0.8f), stone);
        Box("GatePostR", new Vector3(2.4f, y + 1.5f, z + 3), new Vector3(0.8f, 3f, 0.8f), stone);
        var gate = gateGo.AddComponent<Gate>(); gateGo.isStatic = false;
        var plate = Box("Plate", new Vector3(-1.2f, y + 0.03f, z - 4), new Vector3(1f, 0.06f, 1f), gold); plate.isStatic = false;
        var pt = Trigger(plate, new Vector3(1, 20, 1)); var pp = plate.AddComponent<PressurePlate>(); pp.gate = gate;
        Sign("Step on the gold plate, then race the gate", new Vector3(0, y + 2.4f, z - 4.5f));
        z += 0; Raised(ref z, 8, y);

        // 10 GOLDEN DOOR
        var door = Box("GoldenDoor", new Vector3(0, y + 1.6f, z - 1), new Vector3(2.2f, 3.2f, 0.3f), gold); door.isStatic = false;
        Trigger(door, new Vector3(1.2f, 1.2f, 6)); var goal = door.AddComponent<Goal>();
        var glow = new GameObject("DoorGlow").AddComponent<Light>(); glow.type = LightType.Point; glow.color = new Color(1, 0.8f, 0.4f); glow.range = 8; glow.intensity = 3;
        glow.transform.position = door.transform.position + Vector3.back * 1.2f;

        // ---- hero ----
        var hero = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(Hero));
        hero.name = "Hero"; hero.transform.position = new Vector3(0, 0.05f, 1.5f);
        var anim = hero.GetComponent<Animator>(); if (!anim) anim = hero.AddComponent<Animator>();
        anim.runtimeAnimatorController = ctrl; anim.cullingMode = AnimatorCullingMode.AlwaysAnimate;
        var cc = hero.AddComponent<CharacterController>(); cc.height = 1.72f; cc.radius = 0.26f; cc.center = new Vector3(0, 0.88f, 0); cc.stepOffset = 0.35f; cc.slopeLimit = 50; cc.skinWidth = 0.03f;
        var pk = hero.AddComponent<ParkourController>();
        var walkC = Clip("walk_neutral"); var runC = Clip("run_neutral");
        if (walkC) pk.walkSpeed = walkC.averageSpeed.magnitude;       // move exactly as fast as the feet do
        if (runC) pk.runSpeed = runC.averageSpeed.magnitude;

        var camGo = new GameObject("Main Camera", typeof(Camera), typeof(AudioListener)); camGo.tag = "MainCamera";
        var cam = camGo.GetComponent<Camera>(); cam.fieldOfView = 58; cam.nearClipPlane = 0.08f;
        var orbit = camGo.AddComponent<OrbitCamera>(); orbit.target = hero.transform; orbit.distance = 4.2f; orbit.pitch = 16;
        pk.cameraRig = camGo.transform;

        var hud = new GameObject("HUD", typeof(RectTransform)).AddComponent<PalaceHUD>();
        hud.hero = pk; hud.cam = orbit; hud.gates = new[] { gate }; hud.goal = goal;
        new GameObject("EventSystem", typeof(EventSystem), typeof(StandaloneInputModule));

        EditorSceneManager.SaveScene(scene, Scene);
        var list = EditorBuildSettings.scenes.Where(s => s.path != Scene).ToList(); list.Insert(0, new EditorBuildSettingsScene(Scene, true));
        EditorBuildSettings.scenes = list.ToArray();
        Debug.Log("[MotionMind] Palace built, course length " + z.ToString("0") + " m");
    }

    // ---------------- level pieces ----------------
    static void Slab(ref float z, float len) { Box("Floor", new Vector3(0, -0.25f, z + len / 2), new Vector3(5, 0.5f, len), floor); z += len; }
    static void Raised(ref float z, float len, float y)
    {
        Box("Floor", new Vector3(0, y - 0.25f, z + len / 2), new Vector3(5, 0.5f, len), floor);
        Box("Support", new Vector3(0, (y - 12) / 2 - 0.5f, z + len / 2), new Vector3(4.6f, y + 11f, len - 0.2f), stone);
        z += len;
    }
    static void Pillars(float z0, float z1)
    {
        for (float z = z0 + 1; z < z1; z += 3)
            foreach (float x in new[] { -3.2f, 3.2f })
            {
                Box("Pillar", new Vector3(x, 2.5f, z), new Vector3(0.7f, 5f, 0.7f), stone);
                Box("Capital", new Vector3(x, 5.1f, z), new Vector3(1f, 0.25f, 1f), stone);
            }
    }
    static void Carvings(Vector3 c, float len)
    {
        for (float d = -len / 2 + 0.6f; d < len / 2; d += 1.2f)
            Box("Carving", c + new Vector3(-0.02f, 0.4f + Mathf.Sin(d) * 0.3f, d), new Vector3(0.06f, 0.6f, 0.5f), gold).GetComponent<Collider>().enabled = false;
    }
    static Vector3 Torch(Vector3 p)
    {
        var post = Box("TorchPost", p + Vector3.up * 0.6f, new Vector3(0.15f, 1.2f, 0.15f), wood); post.isStatic = false;
        var l = new GameObject("Flame").AddComponent<Light>(); l.type = LightType.Point; l.color = new Color(1, 0.55f, 0.2f); l.range = 6; l.intensity = 2.5f; l.enabled = false;
        l.transform.SetParent(post.transform, false); l.transform.localPosition = new Vector3(0, 0.6f, 0);
        Trigger(post, new Vector3(30, 2, 12)); post.AddComponent<Checkpoint>().flame = l;
        return p;
    }
    static void Spikes(Vector3 p, float offset)
    {
        var pit = new GameObject("SpikeTrap"); pit.transform.SetParent(root.transform); pit.transform.position = p;
        var spikes = new GameObject("Spikes"); spikes.transform.SetParent(pit.transform, false); spikes.transform.localPosition = new Vector3(0, -0.45f, 0);
        for (float x = -2.1f; x <= 2.1f; x += 0.35f)
            for (float zz = -0.4f; zz <= 0.4f; zz += 0.4f)
            {
                var s = GameObject.CreatePrimitive(PrimitiveType.Cylinder); Object.DestroyImmediate(s.GetComponent<Collider>());
                s.transform.SetParent(spikes.transform, false); s.transform.localPosition = new Vector3(x, 0.25f, zz); s.transform.localScale = new Vector3(0.06f, 0.25f, 0.06f);
                s.GetComponent<Renderer>().sharedMaterial = metal;
            }
        var col = pit.AddComponent<BoxCollider>(); col.isTrigger = true; col.size = new Vector3(4.8f, 1f, 1.1f); col.center = new Vector3(0, 0.5f, 0);
        var t = pit.AddComponent<SpikeTrap>(); t.spikes = spikes.transform; t.offset = offset;
    }
    static void Blade(Vector3 pivot, float offset)
    {
        var p = new GameObject("BladePivot"); p.transform.SetParent(root.transform); p.transform.position = pivot;
        var arm = GameObject.CreatePrimitive(PrimitiveType.Cube); arm.transform.SetParent(p.transform, false);
        arm.transform.localPosition = new Vector3(0, -1.8f, 0); arm.transform.localScale = new Vector3(0.06f, 3.6f, 0.06f); arm.GetComponent<Renderer>().sharedMaterial = wood;
        Object.DestroyImmediate(arm.GetComponent<Collider>());
        var blade = GameObject.CreatePrimitive(PrimitiveType.Cylinder); blade.transform.SetParent(p.transform, false);
        blade.transform.localPosition = new Vector3(0, -3.6f, 0); blade.transform.localRotation = Quaternion.Euler(90, 0, 0); blade.transform.localScale = new Vector3(1.3f, 0.02f, 1.3f);
        blade.GetComponent<Renderer>().sharedMaterial = metal;
        Object.DestroyImmediate(blade.GetComponent<Collider>());
        var trig = blade.AddComponent<BoxCollider>(); trig.isTrigger = true; trig.size = new Vector3(0.9f, 4f, 0.9f);
        var rb = blade.AddComponent<Rigidbody>(); rb.isKinematic = true;
        var sw = p.AddComponent<SwingBlade>(); sw.offset = offset;
        blade.AddComponent<BladeRelay>();
    }
    static void Crumble(Vector3 p)
    {
        var t = Box("LooseTile", p, new Vector3(1.4f, 0.3f, 1.2f), floor); t.isStatic = false;
        Trigger(t, new Vector3(1, 3, 1)); t.AddComponent<CrumbleTile>();
    }
    static void Sign(string text, Vector3 p)
    {
        var g = new GameObject("Sign"); g.transform.SetParent(root.transform); g.transform.position = p;
        var tm = g.AddComponent<TextMesh>(); tm.text = text; tm.characterSize = 0.06f; tm.fontSize = 48; tm.anchor = TextAnchor.MiddleCenter; tm.color = new Color(1, 0.93f, 0.75f);
        g.transform.rotation = Quaternion.Euler(0, 0, 0);
    }

    static GameObject Box(string name, Vector3 pos, Vector3 size, Material m)
    {
        var g = GameObject.CreatePrimitive(PrimitiveType.Cube); g.name = name;
        g.transform.SetParent(root ? root.transform : null, true); g.transform.position = pos; g.transform.localScale = size;
        g.GetComponent<Renderer>().sharedMaterial = m; g.isStatic = true; return g;
    }
    /// adds a trigger BoxCollider in addition to the solid one (size relative to the object)
    static BoxCollider Trigger(GameObject g, Vector3 rel)
    {
        var c = g.AddComponent<BoxCollider>(); c.isTrigger = true; c.size = rel; c.center = new Vector3(0, rel.y > 1 ? rel.y / 2 - 0.5f : 0, 0); return c;
    }

    static Material Mat(string name, string tex, float tilePerMeter, Color c)
    {
        var m = new Material(Shader.Find("Standard")) { name = name, color = c };
        if (tex != null)
        {
            var d = AssetDatabase.LoadAssetAtPath<Texture2D>($"Assets/MotionMind/Textures/{tex}_diff.jpg");
            var n = AssetDatabase.LoadAssetAtPath<Texture2D>($"Assets/MotionMind/Textures/{tex}_nor.jpg");
            if (d) { m.mainTexture = d; m.mainTextureScale = Vector2.one * 2; m.color = c; }
            if (n) { m.SetTexture("_BumpMap", n); m.EnableKeyword("_NORMALMAP"); }
        }
        m.SetFloat("_Glossiness", 0.12f);
        AssetDatabase.CreateAsset(m, $"{Gen}/{name}.mat"); return m;
    }

    static void EnsureTag(string tag)
    {
        var tm = new SerializedObject(AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/TagManager.asset")[0]);
        var tags = tm.FindProperty("tags");
        for (int i = 0; i < tags.arraySize; i++) if (tags.GetArrayElementAtIndex(i).stringValue == tag) return;
        tags.InsertArrayElementAtIndex(tags.arraySize); tags.GetArrayElementAtIndex(tags.arraySize - 1).stringValue = tag; tm.ApplyModifiedProperties();
    }

    // ---------------- animator ----------------
    /// Uses Mixamo clips from Assets/MotionMind/Mixamo when present (jump, fall, hang, shimmy, climb, vault, death),
    /// otherwise falls back to the Rocketbox set so the level is always playable.
    static AnimatorController BuildAnimator()
    {
        string p = $"{Gen}/Parkour.controller"; AssetDatabase.DeleteAsset(p);
        var c = AnimatorController.CreateAnimatorControllerAtPath(p);
        foreach (var f in new[] { "Speed", "VertVel", "Shimmy" }) c.AddParameter(f, AnimatorControllerParameterType.Float);
        foreach (var b in new[] { "Grounded", "Hang", "WallRun", "Dead" }) c.AddParameter(b, AnimatorControllerParameterType.Bool);
        foreach (var t in new[] { "ClimbUp", "Vault" }) c.AddParameter(t, AnimatorControllerParameterType.Trigger);
        var layer = c.layers[0]; layer.iKPass = true; c.layers = new[] { layer };
        var sm = c.layers[0].stateMachine;

        var loco = c.CreateBlendTreeInController("Locomotion", out var tree, 0);
        tree.blendParameter = "Speed"; tree.useAutomaticThresholds = false;
        foreach (var n in new[] { "idle_neutral", "walk_neutral", "run_neutral", "run_fast" })
        {
            var clip = Clip(n); if (!clip) continue;
            float v = n.StartsWith("idle") ? 0 : clip.averageSpeed.magnitude;   // threshold = real foot speed -> no sliding
            if (n.StartsWith("idle") || v > 0.2f) { tree.AddChild(clip, v); Debug.Log($"[MotionMind] {n} {v:0.00} m/s"); }
        }
        sm.defaultState = loco;

        AnimationClip fallback = Clip("crouch_idle");
        var air = State(sm, "Air", Clip("fall", "falling_idle", "jump_up", "jump", "jumping") ?? fallback);
        var hang = State(sm, "Hang", Clip("hang", "hanging_idle", "braced_hang") ?? Clip("idle_neutral"));
        var climb = State(sm, "ClimbUp", Clip("climb_up", "climbing", "braced_hang_to_crouch", "climb") ?? fallback);
        var vault = State(sm, "Vault", Clip("vault", "running_jump") ?? fallback);
        var wall = State(sm, "WallRun", Clip("wall_run", "run_fwd", "running") ?? Clip("run_neutral"));
        var dead = State(sm, "Dead", Clip("death", "dying") ?? fallback);

        T(loco, air, 0.12f, ("Grounded", false));
        T(air, loco, 0.1f, ("Grounded", true));
        Any(sm, hang, "Hang", true, 0.1f); T(hang, air, 0.15f, ("Hang", false));
        AnyTrig(sm, climb, "ClimbUp", 0.1f); Exit(climb, loco, 0.2f);
        AnyTrig(sm, vault, "Vault", 0.08f); Exit(vault, loco, 0.15f);
        Any(sm, wall, "WallRun", true, 0.1f); T(wall, air, 0.15f, ("WallRun", false));
        Any(sm, dead, "Dead", true, 0.1f); T(dead, loco, 0.2f, ("Dead", false));
        AssetDatabase.SaveAssets();
        return c;
    }
    static AnimatorState State(AnimatorStateMachine sm, string n, Motion m) { var s = sm.AddState(n); s.motion = m; return s; }
    static void T(AnimatorState a, AnimatorState b, float d, (string p, bool v) cond)
    { var t = a.AddTransition(b); t.hasExitTime = false; t.duration = d; t.AddCondition(cond.v ? AnimatorConditionMode.If : AnimatorConditionMode.IfNot, 0, cond.p); }
    static void Any(AnimatorStateMachine sm, AnimatorState s, string p, bool v, float d)
    { var t = sm.AddAnyStateTransition(s); t.duration = d; t.canTransitionToSelf = false; t.AddCondition(v ? AnimatorConditionMode.If : AnimatorConditionMode.IfNot, 0, p); }
    static void AnyTrig(AnimatorStateMachine sm, AnimatorState s, string p, float d)
    { var t = sm.AddAnyStateTransition(s); t.duration = d; t.canTransitionToSelf = false; t.AddCondition(AnimatorConditionMode.If, 0, p); }
    static void Exit(AnimatorState a, AnimatorState b, float d) { var t = a.AddTransition(b); t.hasExitTime = true; t.exitTime = 0.9f; t.duration = d; }

    static AnimationClip Clip(params string[] names)
    {
        foreach (var dir in new[] { "Assets/MotionMind/Mixamo", "Assets/MotionMind/Kimodo", "Assets/ThirdParty/Rocketbox/Animations" })
        {
            if (!AssetDatabase.IsValidFolder(dir)) continue;
            var clips = AssetDatabase.FindAssets("t:AnimationClip", new[] { dir })
                .SelectMany(g => AssetDatabase.LoadAllAssetsAtPath(AssetDatabase.GUIDToAssetPath(g)).OfType<AnimationClip>())
                .Where(a => !a.name.StartsWith("__preview")).ToList();
            foreach (var n in names)
            {
                var hit = clips.FirstOrDefault(a => a.name.ToLower().Replace(' ', '_') == n) ?? clips.FirstOrDefault(a => a.name.ToLower().Replace(' ', '_').Contains(n));
                if (hit) return hit;
            }
        }
        return null;
    }

    public static void BuildAndroid()
    {
        Build();
        PlayerSettings.companyName = "MotionMind"; PlayerSettings.productName = "MotionMind Palace";
        PlayerSettings.SetApplicationIdentifier(UnityEditor.Build.NamedBuildTarget.Android, "ai.motionmind.palace");
        PlayerSettings.SetScriptingBackend(UnityEditor.Build.NamedBuildTarget.Android, ScriptingImplementation.IL2CPP);
        PlayerSettings.Android.targetArchitectures = AndroidArchitecture.ARM64;
        PlayerSettings.defaultInterfaceOrientation = UIOrientation.LandscapeLeft;
        Directory.CreateDirectory("Builds");
        var r = BuildPipeline.BuildPlayer(new[] { Scene }, "Builds/MotionMindPalace.apk", BuildTarget.Android, BuildOptions.None);
        Debug.Log("[MotionMind] Android build: " + r.summary.result);
    }
}
