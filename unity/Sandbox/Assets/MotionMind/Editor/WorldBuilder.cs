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
        game.clueMat = Mat("Clue", null, new Color(1f, 0.78f, 0.25f), 0.8f);
        game.clueMat.EnableKeyword("_EMISSION"); game.clueMat.SetColor("_EmissionColor", new Color(1f, 0.7f, 0.2f) * 2.5f);

        EditorSceneManager.SaveScene(scene, Scene);
        EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(Scene, true), new EditorBuildSettingsScene("Assets/MotionMind/Scenes/Palace.unity", true) };
        Debug.Log("[MotionMind] World scene built");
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
        foreach (var id in ids)
        {
            var d = LocationData.Load(id);
            foreach (Transform t in city.transform) Object.DestroyImmediate(t.gameObject);
            city.Build(d);
            foreach (Transform t in city.transform) if (!t.gameObject.activeSelf) Object.DestroyImmediate(t.gameObject);
            Vector3 lm = city.landmark.center; Vector3 spot = city.roadPoints[0]; float bestD = 1e9f;
            foreach (var p in city.roadPoints) { float dd = Mathf.Abs(Vector3.Distance(p, lm) - 55); if (dd < bestD) { bestD = dd; spot = p; } }
            hero.transform.position = spot; hero.transform.rotation = Quaternion.LookRotation(Vector3.ProjectOnPlane(lm - spot, Vector3.up));
            cam.transform.position = spot - hero.transform.forward * 4.5f + Vector3.up * 2.4f; cam.transform.LookAt(spot + Vector3.up * 1.3f + hero.transform.forward * 20f);
            cam.Render(); RenderTexture.active = rt;
            var tex = new Texture2D(1280, 720, TextureFormat.RGB24, false); tex.ReadPixels(new Rect(0, 0, 1280, 720), 0, 0); tex.Apply();
            File.WriteAllBytes($"Shots/world_{id}.png", tex.EncodeToPNG());
        }
        Debug.Log("[MotionMind] world shots done");
    }
}
