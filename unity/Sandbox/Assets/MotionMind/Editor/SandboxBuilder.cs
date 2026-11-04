using System.IO;
using System.Linq;
using Unity.AI.Navigation;
using UnityEditor;
using UnityEditor.Animations;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.AI;
using UnityEngine.EventSystems;

/// Menu: MotionMind > Build Sandbox Scene. Rebuilds the whole playable town from code so nothing is hand-placed
/// and every change is reviewable in git. Also usable headless:
///   Unity.exe -batchmode -projectPath unity/Sandbox -executeMethod SandboxBuilder.BuildAndroid -quit
public static class SandboxBuilder
{
    const string Gen = "Assets/MotionMind/Generated";
    const string Anims = "Assets/ThirdParty/Rocketbox/Animations";
    const string Hero = "Assets/ThirdParty/Rocketbox/Avatars/Adults/Female_Adult_01/Export/Female_Adult_01.fbx";
    const string Tex = "Assets/MotionMind/Textures";
    static readonly string[] EmoteNames = { "wave", "sit_down_chair", "sit_stand_up_chair", "idle_look_around" };

    [MenuItem("MotionMind/Build Sandbox Scene")]
    public static void BuildScene()
    {
        Directory.CreateDirectory(Gen);
        var ctrl = BuildAnimator(out var ov);
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

        // ---- light & sky ----
        var sun = new GameObject("Sun").AddComponent<Light>();
        sun.type = LightType.Directional; sun.intensity = 1.25f; sun.color = new Color(1f, 0.95f, 0.87f);
        sun.shadows = LightShadows.Soft; sun.shadowStrength = 0.85f;
        sun.transform.rotation = Quaternion.Euler(42, -35, 0);
        RenderSettings.skybox = AssetDatabase.GetBuiltinExtraResource<Material>("Default-Skybox.mat");
        RenderSettings.sun = sun;
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Skybox;
        RenderSettings.fog = true; RenderSettings.fogMode = FogMode.Linear;
        RenderSettings.fogStartDistance = 60; RenderSettings.fogEndDistance = 220; RenderSettings.fogColor = new Color(0.72f, 0.8f, 0.88f);
        QualitySettings.shadowDistance = 60; QualitySettings.shadowCascades = 2;

        // ---- town blockout ----
        var world = new GameObject("World");
        var grass = Mat("Grass", "ground", 40, new Color(0.55f, 0.62f, 0.45f));
        var road = Mat("Road", "path", 6, new Color(0.6f, 0.6f, 0.6f));
        var wood = Mat("Wood", "wood", 1, new Color(0.62f, 0.45f, 0.3f));
        var wall = Mat("Wall", null, 1, new Color(0.82f, 0.79f, 0.74f));
        var roof = Mat("Roof", null, 1, new Color(0.45f, 0.24f, 0.2f));
        var metal = Mat("CarPaint", null, 1, new Color(0.62f, 0.07f, 0.08f)); metal.SetFloat("_Glossiness", 0.85f); metal.SetFloat("_Metallic", 0.6f);

        Box("Ground", world, new Vector3(0, -0.05f, 0), new Vector3(160, 0.1f, 160), grass);
        Box("Road_NS", world, new Vector3(0, 0.01f, 0), new Vector3(7, 0.02f, 160), road);
        Box("Road_EW", world, new Vector3(0, 0.012f, 0), new Vector3(160, 0.02f, 7), road);
        var rng = new System.Random(7);
        foreach (int sx in new[] { -1, 1 })
            foreach (int sz in new[] { -1, 1 })
                for (int i = 0; i < 4; i++)
                {
                    float h = 5 + (float)rng.NextDouble() * 9;
                    var p = new Vector3(sx * (12 + i % 2 * 13), h / 2, sz * (12 + i / 2 * 14));
                    Box($"Building_{sx}{sz}{i}", world, p, new Vector3(10, h, 10), wall);
                    Box($"Roof_{sx}{sz}{i}", world, p + Vector3.up * (h / 2 + 0.15f), new Vector3(10.6f, 0.3f, 10.6f), roof);
                }

        // ---- things she can interact with ----
        var props = new GameObject("Props");
        Prop("crate", props, new Vector3(2.2f, 0.25f, 6), new Vector3(0.5f, 0.5f, 0.5f), wood, 12, InteractKind.Carry);
        Prop("box", props, new Vector3(-2.5f, 0.17f, 9), new Vector3(0.34f, 0.34f, 0.34f), wood, 4, InteractKind.Carry);
        Prop("big crate", props, new Vector3(-2.2f, 0.6f, 14), new Vector3(1.2f, 1.2f, 1.2f), wood, 120, InteractKind.Push);
        var car = Prop("car", props, new Vector3(5.5f, 0.75f, 18), new Vector3(1.9f, 1.4f, 4.3f), metal, 900, InteractKind.Push);
        var cabin = Box("Cabin", car.gameObject, car.transform.position + new Vector3(0, 0.95f, -0.3f), new Vector3(1.7f, 0.6f, 2.2f), metal);
        cabin.isStatic = false; Object.DestroyImmediate(cabin.GetComponent<Collider>());
        Prop("bench", props, new Vector3(-4.6f, 0.25f, 4), new Vector3(1.8f, 0.5f, 0.5f), wood, 0, InteractKind.Use);

        // ---- hero ----
        var heroPrefab = AssetDatabase.LoadAssetAtPath<GameObject>(Hero);
        var hero = (GameObject)PrefabUtility.InstantiatePrefab(heroPrefab);
        hero.name = "Hero"; hero.transform.position = new Vector3(0, 0, 2);
        var anim = hero.GetComponent<Animator>();
        if (!anim) anim = hero.AddComponent<Animator>();
        anim.runtimeAnimatorController = ov; anim.applyRootMotion = true; anim.cullingMode = AnimatorCullingMode.AlwaysAnimate;
        var agent = hero.AddComponent<NavMeshAgent>(); agent.radius = 0.28f; agent.height = 1.7f; agent.speed = 4; agent.angularSpeed = 0; agent.acceleration = 50;
        var motor = hero.AddComponent<HeroMotor>();
        var brain = hero.AddComponent<HeroBrain>();
        brain.motor = motor; brain.overrides = ov;
        brain.emotes = EmoteNames.Select(Clip).Where(c => c).ToArray();

        // ---- camera, controls, HUD ----
        var camGo = new GameObject("Main Camera", typeof(Camera), typeof(AudioListener)); camGo.tag = "MainCamera";
        var cam = camGo.GetComponent<Camera>(); cam.fieldOfView = 55; cam.nearClipPlane = 0.1f; cam.farClipPlane = 400;
        var orbit = camGo.AddComponent<OrbitCamera>(); orbit.target = hero.transform;
        motor.cameraRig = camGo.transform;
        var ctl = new GameObject("Controls").AddComponent<TouchControls>(); ctl.hero = motor; ctl.cam = orbit;
        var hud = new GameObject("HUD", typeof(RectTransform)).AddComponent<SandboxUI>(); hud.brain = brain;
        new GameObject("EventSystem", typeof(EventSystem), typeof(StandaloneInputModule));

        // ---- navmesh (movable props carve holes at runtime instead of being baked in) ----
        var surf = world.AddComponent<NavMeshSurface>();
        surf.collectObjects = CollectObjects.All; surf.useGeometry = NavMeshCollectGeometry.PhysicsColliders;
        surf.agentTypeID = 0;
        surf.BuildNavMesh();
        NavMeshData data = surf.navMeshData;
        AssetDatabase.CreateAsset(data, $"{Gen}/Sandbox_NavMesh.asset");

        Directory.CreateDirectory("Assets/MotionMind/Scenes");
        const string path = "Assets/MotionMind/Scenes/Sandbox.unity";
        EditorSceneManager.SaveScene(scene, path);
        EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(path, true) };
        Debug.Log("[MotionMind] Sandbox scene built: " + path);
    }

    // ---------- animator: locomotion blend by REAL clip speed, so travel = foot speed (no sliding) ----------
    static AnimatorController BuildAnimator(out AnimatorOverrideController ov)
    {
        string p = $"{Gen}/Hero.controller";
        AssetDatabase.DeleteAsset(p);
        var c = AnimatorController.CreateAnimatorControllerAtPath(p);
        c.AddParameter("Speed", AnimatorControllerParameterType.Float);
        c.AddParameter("Crouch", AnimatorControllerParameterType.Bool);
        c.AddParameter("Emote", AnimatorControllerParameterType.Trigger);
        var layer = c.layers[0]; layer.iKPass = true; c.layers = new[] { layer };
        var sm = c.layers[0].stateMachine;

        var loco = c.CreateBlendTreeInController("Locomotion", out var tree, 0);
        tree.blendParameter = "Speed"; tree.useAutomaticThresholds = false;
        foreach (var n in new[] { "idle_neutral", "walk_neutral", "walk_fast", "run_neutral" })
        {
            var clip = Clip(n);
            if (!clip) { Debug.LogError("[MotionMind] missing clip " + n); continue; }
            float speed = n.StartsWith("idle") ? 0 : clip.averageSpeed.magnitude;
            tree.AddChild(clip, speed);
            Debug.Log($"[MotionMind] {n}: {speed:0.00} m/s");
        }
        sm.defaultState = loco;

        var crouch = sm.AddState("Crouch"); crouch.motion = Clip("crouch_idle");
        var toC = loco.AddTransition(crouch); toC.AddCondition(AnimatorConditionMode.If, 0, "Crouch"); toC.duration = 0.3f; toC.hasExitTime = false;
        var fromC = crouch.AddTransition(loco); fromC.AddCondition(AnimatorConditionMode.IfNot, 0, "Crouch"); fromC.duration = 0.35f; fromC.hasExitTime = false;

        var slot = new AnimationClip { name = "EMOTE_SLOT" };
        AssetDatabase.AddObjectToAsset(slot, c);
        var emote = sm.AddState("Emote"); emote.motion = slot;
        var toE = sm.AddAnyStateTransition(emote); toE.AddCondition(AnimatorConditionMode.If, 0, "Emote"); toE.duration = 0.25f; toE.canTransitionToSelf = false;
        var fromE = emote.AddTransition(loco); fromE.hasExitTime = true; fromE.exitTime = 0.92f; fromE.duration = 0.3f;

        string op = $"{Gen}/Hero.overrideController";
        AssetDatabase.DeleteAsset(op);
        ov = new AnimatorOverrideController(c) { name = "Hero" };
        AssetDatabase.CreateAsset(ov, op);
        AssetDatabase.SaveAssets();
        return c;
    }

    static AnimationClip Clip(string name)
    {
        foreach (var guid in AssetDatabase.FindAssets("t:AnimationClip", new[] { Anims }))
        {
            var path = AssetDatabase.GUIDToAssetPath(guid);
            var clip = AssetDatabase.LoadAllAssetsAtPath(path).OfType<AnimationClip>()
                .FirstOrDefault(a => a.name == name && !a.name.StartsWith("__preview"));
            if (clip) return clip;
        }
        return null;
    }

    // ---------- helpers ----------
    static Material Mat(string name, string tex, float tile, Color fallback)
    {
        var m = new Material(Shader.Find("Standard")) { name = name, color = fallback };
        if (tex != null)
        {
            var d = AssetDatabase.LoadAssetAtPath<Texture2D>($"{Tex}/{tex}_diff.jpg");
            var n = AssetDatabase.LoadAssetAtPath<Texture2D>($"{Tex}/{tex}_nor.jpg");
            if (d) { m.mainTexture = d; m.color = Color.white; m.mainTextureScale = Vector2.one * tile; }
            if (n) { m.SetTexture("_BumpMap", n); m.EnableKeyword("_NORMALMAP"); }
        }
        m.SetFloat("_Glossiness", 0.15f);
        AssetDatabase.CreateAsset(m, $"{Gen}/{name}.mat");
        return m;
    }

    static GameObject Box(string name, GameObject parent, Vector3 pos, Vector3 size, Material m)
    {
        var g = GameObject.CreatePrimitive(PrimitiveType.Cube);
        g.name = name; g.transform.SetParent(parent.transform, true);
        g.transform.position = pos; g.transform.localScale = size;
        g.GetComponent<Renderer>().sharedMaterial = m;
        g.isStatic = true;
        return g;
    }

    static Interactable Prop(string label, GameObject parent, Vector3 pos, Vector3 size, Material m, float mass, InteractKind kind)
    {
        var g = Box(label, parent, pos, size, m); g.isStatic = false;
        if (mass > 0) { var rb = g.AddComponent<Rigidbody>(); rb.mass = mass; rb.interpolation = RigidbodyInterpolation.Interpolate; }
        var ob = g.AddComponent<NavMeshObstacle>(); ob.carving = true; ob.carveOnlyStationary = true;
        var mod = g.AddComponent<NavMeshModifier>(); mod.ignoreFromBuild = true;
        var it = g.AddComponent<Interactable>(); it.label = label; it.kind = kind;
        return it;
    }

    // ---------- headless Android build ----------
    public static void BuildAndroid()
    {
        BuildScene();
        PlayerSettings.companyName = "MotionMind"; PlayerSettings.productName = "MotionMind Sandbox";
        PlayerSettings.SetApplicationIdentifier(UnityEditor.Build.NamedBuildTarget.Android, "ai.motionmind.sandbox");
        PlayerSettings.SetScriptingBackend(UnityEditor.Build.NamedBuildTarget.Android, ScriptingImplementation.IL2CPP);
        PlayerSettings.Android.targetArchitectures = AndroidArchitecture.ARM64;
        PlayerSettings.defaultInterfaceOrientation = UIOrientation.LandscapeLeft;
        PlayerSettings.insecureHttpOption = InsecureHttpOption.AlwaysAllowed;   // dev server on the LAN is plain http
        Directory.CreateDirectory("Builds");
        var r = BuildPipeline.BuildPlayer(new BuildPlayerOptions
        {
            scenes = new[] { "Assets/MotionMind/Scenes/Sandbox.unity" },
            locationPathName = "Builds/MotionMindSandbox.apk", target = BuildTarget.Android, options = BuildOptions.None
        });
        Debug.Log("[MotionMind] Android build: " + r.summary.result + " " + r.summary.totalSize / 1048576 + " MB");
    }
}
