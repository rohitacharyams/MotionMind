using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

/// MotionMind > Build World Scene. One scene; the city is generated at runtime from the random location.
public static class WorldBuilder
{
    const string Gen = "Assets/MotionMind/Generated", Scene = "Assets/MotionMind/Scenes/World.unity";
    const string Hero = "Assets/ThirdParty/Rocketbox/Avatars/Adults/Female_Adult_01/Export/Female_Adult_01.fbx";

    [MenuItem("MotionMind/Build World Scene")]
    public static void Build()
    {
        if (!File.Exists($"{Gen}/Parkour.controller")) PalaceBuilder.Build();   // creates the animator we reuse
        var ctrl = AssetDatabase.LoadAssetAtPath<RuntimeAnimatorController>($"{Gen}/Parkour.controller");
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

        var sun = new GameObject("Sun").AddComponent<Light>();
        sun.type = LightType.Directional; sun.intensity = 1.35f; sun.color = new Color(1f, 0.94f, 0.84f); sun.shadows = LightShadows.Soft;
        sun.transform.rotation = Quaternion.Euler(38, -40, 0); RenderSettings.sun = sun;
        var sky = new Material(Shader.Find("Skybox/Procedural")); sky.SetFloat("_AtmosphereThickness", 1.05f); sky.SetFloat("_SunSize", 0.04f);
        AssetDatabase.CreateAsset(sky, $"{Gen}/WorldSky.mat");
        RenderSettings.skybox = sky; RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Skybox;
        RenderSettings.fog = true; RenderSettings.fogMode = FogMode.Linear; RenderSettings.fogStartDistance = 120; RenderSettings.fogEndDistance = 380;
        RenderSettings.fogColor = new Color(0.74f, 0.8f, 0.88f);
        QualitySettings.shadowDistance = 70;

        var city = new GameObject("City").AddComponent<CityBuilder>();
        city.wallMat = Mat("CityWall", null, new Color(0.83f, 0.8f, 0.75f), 0.1f);
        city.roofMat = Mat("CityRoof", null, new Color(0.5f, 0.48f, 0.46f), 0.05f);
        city.roadMat = Mat("Asphalt", null, new Color(0.22f, 0.22f, 0.24f), 0.15f);
        city.walkMat = Mat("Paving", "path", new Color(0.85f, 0.83f, 0.8f), 0.1f);
        city.parkMat = Mat("Lawn", "ground", new Color(0.62f, 0.78f, 0.5f), 0.05f);
        city.waterMat = Mat("Water", null, new Color(0.16f, 0.36f, 0.5f), 0.92f);
        city.groundMat = Mat("CityGround", "ground", new Color(0.7f, 0.68f, 0.6f), 0.05f); city.groundMat.mainTextureScale = Vector2.one * 120;
        city.landmarkMat = Mat("Landmark", null, new Color(0.97f, 0.95f, 0.9f), 0.55f);
        city.baseMat = Mat("RuntimeBase", null, Color.white, 0.2f);
        city.glowMat = Mat("RuntimeGlow", null, Color.white, 0.3f);
        city.glowMat.EnableKeyword("_EMISSION"); city.glowMat.SetColor("_EmissionColor", Color.white);
        city.glowMat.globalIlluminationFlags = MaterialGlobalIlluminationFlags.RealtimeEmissive;
        // Standard shader in Cutout mode, saved as an asset so the build keeps the _ALPHATEST_ON variant
        city.cutoutMat = Mat("TreeCutout", null, Color.white, 0.05f);
        city.cutoutMat.SetFloat("_Mode", 1); city.cutoutMat.SetFloat("_Cutoff", 0.45f);
        city.cutoutMat.SetOverrideTag("RenderType", "TransparentCutout"); city.cutoutMat.EnableKeyword("_ALPHATEST_ON");
        city.cutoutMat.SetInt("_SrcBlend", 1); city.cutoutMat.SetInt("_DstBlend", 0); city.cutoutMat.SetInt("_ZWrite", 1);
        city.cutoutMat.renderQueue = 2450; city.cutoutMat.mainTexture = Resources.Load<Texture2D>("Trees/jacaranda_tree");
        EditorUtility.SetDirty(city.cutoutMat);
        city.parkMat.color = new Color(0.42f, 0.52f, 0.3f);     // natural lawn, not neon

        var hero = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(Hero));
        hero.name = "Hero";
        var anim = hero.GetComponent<Animator>(); if (!anim) anim = hero.AddComponent<Animator>();
        anim.runtimeAnimatorController = ctrl; anim.cullingMode = AnimatorCullingMode.AlwaysAnimate;
        var cc = hero.AddComponent<CharacterController>(); cc.height = 1.72f; cc.radius = 0.26f; cc.center = new Vector3(0, 0.88f, 0); cc.stepOffset = 0.4f; cc.skinWidth = 0.03f;
        var pk = hero.AddComponent<ParkourController>(); pk.walkSpeed = 1.16f; pk.runSpeed = 2.66f;

        var camGo = new GameObject("Main Camera", typeof(Camera), typeof(AudioListener)); camGo.tag = "MainCamera";
        var cam = camGo.GetComponent<Camera>(); cam.fieldOfView = 60; cam.nearClipPlane = 0.08f; cam.farClipPlane = 600;
        var orbit = camGo.AddComponent<OrbitCamera>(); orbit.target = hero.transform; orbit.distance = 4.5f; orbit.pitch = 14;
        pk.cameraRig = camGo.transform;

        var game = new GameObject("WorldGame").AddComponent<WorldGame>();
        game.city = city; game.hero = pk; game.cam = orbit;

        // ---- co-op: NetworkManager + runtime-registered prefabs ----
        var playerPrefab = MakePlayerPrefab(ctrl);
        var sessGo = new GameObject("CoopSession"); sessGo.AddComponent<Unity.Netcode.NetworkObject>(); sessGo.AddComponent<CoopSession>();
        var sessionPrefab = PrefabUtility.SaveAsPrefabAsset(sessGo, $"{Gen}/CoopSession.prefab"); Object.DestroyImmediate(sessGo);
        var nmGo = new GameObject("NetworkManager");
        nmGo.AddComponent<Unity.Netcode.Transports.UTP.UnityTransport>();
        var nm = nmGo.AddComponent<Unity.Netcode.NetworkManager>();
        nm.NetworkConfig = new Unity.Netcode.NetworkConfig { NetworkTransport = nmGo.GetComponent<Unity.Netcode.Transports.UTP.UnityTransport>(), EnableSceneManagement = false };
        var net = nmGo.AddComponent<CoopNet>(); net.game = game; net.playerPrefab = playerPrefab; net.sessionPrefab = sessionPrefab;
        game.net = net;
        var crowd = new GameObject("Crowd").AddComponent<Crowd>(); CrowdSetup.Configure(crowd); game.crowd = crowd;
        game.gameObject.AddComponent<AutoPlay>();
        game.clueMat = Mat("Clue", null, new Color(1f, 0.78f, 0.25f), 0.8f);
        game.clueMat.EnableKeyword("_EMISSION"); game.clueMat.SetColor("_EmissionColor", new Color(1f, 0.7f, 0.2f) * 2.5f);

        EditorSceneManager.SaveScene(scene, Scene);
        EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(Scene, true), new EditorBuildSettingsScene("Assets/MotionMind/Scenes/Palace.unity", true) };
        Debug.Log("[MotionMind] World scene built");
    }

    public static void BuildWindows()
    {
        Build();
        PlayerSettings.companyName = "MotionMind"; PlayerSettings.productName = "Where On Earth";
        PlayerSettings.fullScreenMode = FullScreenMode.Windowed; PlayerSettings.defaultScreenWidth = 1280; PlayerSettings.defaultScreenHeight = 720;
        PlayerSettings.runInBackground = true; PlayerSettings.resizableWindow = true;
        var r = BuildPipeline.BuildPlayer(new[] { Scene }, "Builds/Win/WhereOnEarth.exe", BuildTarget.StandaloneWindows64, BuildOptions.Development);
        Debug.Log($"[MotionMind] Windows build: {r.summary.result} errors={r.summary.totalErrors}");
        if (r.summary.result != UnityEditor.Build.Reporting.BuildResult.Succeeded) EditorApplication.Exit(1);
    }

    public static void BuildAndroid()
    {
        // Unity's bundled OpenJDK module may be missing; fall back to any installed JDK 17 (Microsoft / Temurin / env)
        var embedded = Path.Combine(EditorApplication.applicationContentsPath, "PlaybackEngines/AndroidPlayer/OpenJDK");
        if (Directory.Exists(embedded))
        {
            EditorPrefs.SetBool("JdkUseEmbedded", true);
            UnityEditor.Android.AndroidExternalToolsSettings.jdkRootPath = embedded;
            Debug.Log("[MotionMind] using JDK " + embedded);
        }
        else
        {
            string jdk = System.Environment.GetEnvironmentVariable("JAVA_HOME");
            foreach (var root in new[] { @"C:\Program Files\Microsoft", @"C:\Program Files\Eclipse Adoptium", @"C:\Program Files\Java" })
                if ((string.IsNullOrEmpty(jdk) || !File.Exists(Path.Combine(jdk, "bin/java.exe"))) && Directory.Exists(root))
                    foreach (var d in Directory.GetDirectories(root, "jdk-17*")) if (File.Exists(Path.Combine(d, "bin/java.exe"))) jdk = d;
            if (string.IsNullOrEmpty(jdk)) throw new System.Exception("No JDK 17 found - install Android module 'OpenJDK' in Unity Hub");
            EditorPrefs.SetBool("JdkUseEmbedded", false);
            UnityEditor.Android.AndroidExternalToolsSettings.jdkRootPath = jdk;
            Debug.Log("[MotionMind] using JDK " + jdk);
        }
        Build();
        PlayerSettings.companyName = "MotionMind"; PlayerSettings.productName = "Where On Earth";
        PlayerSettings.SetApplicationIdentifier(UnityEditor.Build.NamedBuildTarget.Android, "ai.motionmind.whereonearth");
        PlayerSettings.SetScriptingBackend(UnityEditor.Build.NamedBuildTarget.Android, ScriptingImplementation.IL2CPP);
        PlayerSettings.Android.targetArchitectures = AndroidArchitecture.ARM64;
        PlayerSettings.Android.minSdkVersion = AndroidSdkVersions.AndroidApiLevel26;
        PlayerSettings.Android.forceInternetPermission = true;            // LAN co-op
        PlayerSettings.defaultInterfaceOrientation = UIOrientation.AutoRotation;
        PlayerSettings.allowedAutorotateToPortrait = false; PlayerSettings.allowedAutorotateToPortraitUpsideDown = false;
        PlayerSettings.allowedAutorotateToLandscapeLeft = true; PlayerSettings.allowedAutorotateToLandscapeRight = true;
        EditorUserBuildSettings.buildAppBundle = false;
        var r = BuildPipeline.BuildPlayer(new[] { Scene }, "Builds/WhereOnEarth.apk", BuildTarget.Android, BuildOptions.None);
        Debug.Log($"[MotionMind] Android build: {r.summary.result} size={r.summary.totalSize / 1048576} MB errors={r.summary.totalErrors}");
        if (r.summary.result != UnityEditor.Build.Reporting.BuildResult.Succeeded) EditorApplication.Exit(1);
    }

    static GameObject MakePlayerPrefab(RuntimeAnimatorController ctrl)
    {
        var p = (GameObject)Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>(Hero));
        p.name = "NetPlayer";
        var anim = p.GetComponent<Animator>(); if (!anim) anim = p.AddComponent<Animator>();
        anim.runtimeAnimatorController = ctrl; anim.cullingMode = AnimatorCullingMode.AlwaysAnimate;
        var cc = p.AddComponent<CharacterController>(); cc.height = 1.72f; cc.radius = 0.26f; cc.center = new Vector3(0, 0.88f, 0); cc.stepOffset = 0.4f; cc.skinWidth = 0.03f;
        var pk = p.AddComponent<ParkourController>(); pk.walkSpeed = 1.16f; pk.runSpeed = 2.66f;
        p.AddComponent<Unity.Netcode.NetworkObject>();
        var nt = p.AddComponent<OwnerNetworkTransform>(); nt.SyncScaleX = nt.SyncScaleY = nt.SyncScaleZ = false; nt.SyncRotAngleX = nt.SyncRotAngleZ = false;
        var na = p.AddComponent<OwnerNetworkAnimator>(); na.Animator = anim;
        p.AddComponent<NetPlayer>();
        var prefab = PrefabUtility.SaveAsPrefabAsset(p, $"{Gen}/NetPlayer.prefab");
        Object.DestroyImmediate(p);
        return prefab;
    }

    static Material Mat(string name, string tex, Color c, float gloss)
    {
        var m = new Material(Shader.Find("Standard")) { name = name, color = c };
        if (tex != null)
        {
            var d = AssetDatabase.LoadAssetAtPath<Texture2D>($"Assets/MotionMind/Textures/{tex}_diff.jpg");
            var n = AssetDatabase.LoadAssetAtPath<Texture2D>($"Assets/MotionMind/Textures/{tex}_nor.jpg");
            if (d) m.mainTexture = d; if (n) { m.SetTexture("_BumpMap", n); m.EnableKeyword("_NORMALMAP"); }
        }
        m.SetFloat("_Glossiness", gloss);
        string p = $"{Gen}/{name}.mat"; AssetDatabase.DeleteAsset(p); AssetDatabase.CreateAsset(m, p); return m;
    }

    /// Batch: build + render one shot per location so we can see each city.
    public static void Shots()
    {
        Build();
        EditorSceneManager.OpenScene(Scene);
        var city = Object.FindFirstObjectByType<CityBuilder>(); var cam = Camera.main; var hero = GameObject.Find("Hero");
        Directory.CreateDirectory("Shots");
        var rt = new RenderTexture(1280, 720, 24); cam.targetTexture = rt;
        var ids = JsonUtility.FromJson<LocationIndex>(Resources.Load<TextAsset>("Locations/index").text).ids;
        AnimationClip idle = null;
        foreach (var g in AssetDatabase.FindAssets("t:AnimationClip", new[] { "Assets/ThirdParty/Rocketbox/Animations" }))
            foreach (var o in AssetDatabase.LoadAllAssetsAtPath(AssetDatabase.GUIDToAssetPath(g)))
                if (o is AnimationClip c && c.name == "idle_neutral") idle = c;
        foreach (var id in ids)
        {
            var d = LocationData.Load(id);
            city.Build(d);
            Vector3 lm = city.landmarkPos; float r0 = city.landmarkRadius + 12, r1 = city.landmarkRadius + 95;
            Vector3 spot = city.roadPoints[0]; float bestD = 1e9f;
            foreach (var p in city.roadPoints) { float dd = Vector3.Distance(p, lm); float sc = dd < r0 ? 1e6f : Mathf.Abs(dd - (r0 + 25)); if (sc < bestD) { bestD = sc; spot = p; } }
            Vector3 fwd = Vector3.ProjectOnPlane(lm - spot, Vector3.up).normalized; if (fwd.sqrMagnitude < 0.1f) fwd = Vector3.forward;
            hero.transform.position = spot; hero.transform.rotation = Quaternion.LookRotation(fwd);
            if (idle) idle.SampleAnimation(hero, 0.5f);
            float top = Mathf.Min(city.landmark.max.y, 300);
            cam.transform.position = spot - fwd * 10f + Vector3.up * 5f + Vector3.Cross(Vector3.up, fwd) * 1.5f;
            cam.transform.rotation = Quaternion.LookRotation((lm + Vector3.up * top * 0.35f) - cam.transform.position);
            cam.fieldOfView = 62;
            cam.Render(); RenderTexture.active = rt;
            var tex = new Texture2D(1280, 720, TextureFormat.RGB24, false); tex.ReadPixels(new Rect(0, 0, 1280, 720), 0, 0); tex.Apply();
            File.WriteAllBytes($"Shots/world_{id}.png", tex.EncodeToPNG());
            Debug.Log($"[MotionMind] {id}: landmark r={city.landmarkRadius:0} spots={city.roadPoints.Count} meshes={city.GetComponentsInChildren<MeshFilter>().Length}");
        }
        Debug.Log("[MotionMind] world shots done");
    }
}
