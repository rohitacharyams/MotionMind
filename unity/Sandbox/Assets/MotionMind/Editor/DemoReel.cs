using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Animations;
using UnityEngine.Playables;

/// Renders a showcase video for the store page: the realistic Rocketbox character performs each pack clip
/// on a studio floor, with the clip name on screen. Writes PNG frames; ffmpeg (or OpenCV) turns them into MP4.
///   Unity.exe -batchmode -projectPath unity/Sandbox -executeMethod DemoReel.Render -quit
public static class DemoReel
{
    const string Hero = "Assets/ThirdParty/Rocketbox/Avatars/Adults/Female_Adult_01/Export/Female_Adult_01.fbx";
    const string Clips = "Assets/MotionMind/Kimodo";
    static readonly string[] Order = {
        "walk_fwd","run_fwd","running_jump","vault","climb_up","hang","shimmy","jump_up","jump_turn","spin_turn","cartwheel","fall",
        "jab_cross","uppercut","front_kick","roundhouse_kick","death",
        "pick_up","push","throw_ball","point","wave","celebrate",
        "golf_swing","tennis_serve","basketball_shot","soccer_kick","cricket_bowl","baseball_pitch",
        "hip_hop_groove","moonwalk","salsa_basic","guitar_strum","drumming",
        "squat","burpee","jumping_jacks","kettlebell_swing" };
    const int W = 1280, H = 720, FPS = 30;
    const float PerClip = 2.2f;

    public static void Render() => RenderClips(Order);
    public static void Test() => RenderClips(new[] { "walk_fwd", "vault", "roundhouse_kick" });

    static void RenderClips(string[] order)
    {
        var scene = UnityEditor.SceneManagement.EditorSceneManager.NewScene(UnityEditor.SceneManagement.NewSceneSetup.EmptyScene);
        // studio: light grey cyclorama, soft key + rim light
        var floor = GameObject.CreatePrimitive(PrimitiveType.Plane); floor.transform.localScale = Vector3.one * 6;
        var fm = new Material(Shader.Find("Standard")) { color = new Color(0.82f, 0.83f, 0.86f) }; fm.SetFloat("_Glossiness", 0.25f);
        floor.GetComponent<Renderer>().sharedMaterial = fm;
        var key = new GameObject("Key").AddComponent<Light>(); key.type = LightType.Directional; key.intensity = 1.25f; key.shadows = LightShadows.Soft;
        key.transform.rotation = Quaternion.Euler(40, -30, 0);
        var rim = new GameObject("Rim").AddComponent<Light>(); rim.type = LightType.Directional; rim.intensity = 0.6f; rim.color = new Color(0.75f, 0.85f, 1f);
        rim.transform.rotation = Quaternion.Euler(20, 150, 0);
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Trilight;
        RenderSettings.ambientSkyColor = new Color(0.7f, 0.72f, 0.78f); RenderSettings.ambientEquatorColor = new Color(0.55f, 0.56f, 0.6f); RenderSettings.ambientGroundColor = new Color(0.3f, 0.3f, 0.32f);

        var hero = (GameObject)Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>(Hero));
        var anim = hero.GetComponent<Animator>() ?? hero.AddComponent<Animator>();
        anim.applyRootMotion = false;
        anim.cullingMode = AnimatorCullingMode.AlwaysAnimate;   // otherwise limbs aren't posed when the renderer isn't 'visible' yet

        var camGo = new GameObject("Cam"); var cam = camGo.AddComponent<Camera>();
        cam.backgroundColor = new Color(0.86f, 0.87f, 0.9f); cam.clearFlags = CameraClearFlags.SolidColor; cam.fieldOfView = 32;
        var rt = new RenderTexture(W, H, 24) { antiAliasing = 8 }; cam.targetTexture = rt;
        var tex = new Texture2D(W, H, TextureFormat.RGB24, false);

        string outDir = Path.GetFullPath("Shots/reel"); if (Directory.Exists(outDir)) Directory.Delete(outDir, true); Directory.CreateDirectory(outDir);
        var labels = new System.Text.StringBuilder();
        int frame = 0;
        foreach (var name in order)
        {
            var clip = AssetDatabase.LoadAllAssetsAtPath($"{Clips}/{name}.fbx").OfType<AnimationClip>().FirstOrDefault(c => !c.name.StartsWith("__preview"));
            if (!clip) { Debug.LogWarning("[Reel] missing " + name); continue; }
            int n = Mathf.RoundToInt(Mathf.Min(PerClip, clip.length) * FPS);
            var graph = PlayableGraph.Create("reel");
            graph.SetTimeUpdateMode(DirectorUpdateMode.Manual);
            var output = AnimationPlayableOutput.Create(graph, "out", anim);
            var cp = AnimationClipPlayable.Create(graph, clip);
            cp.SetApplyFootIK(true);
            output.SetSourcePlayable(cp);
            Debug.Log($"[Reel] {name}: humanoid={clip.humanMotion} len={clip.length:0.00}s avatarValid={(anim.avatar && anim.avatar.isValid && anim.avatar.isHuman)}");
            for (int i = 0; i < n; i++)
            {
                float t = i / (float)FPS;
                hero.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
                cp.SetTime(t);
                graph.Evaluate();
                // camera: 3/4 front view that slowly orbits, framed on the body
                var hips = anim.isHuman ? anim.GetBoneTransform(HumanBodyBones.Hips) : hero.transform;
                Vector3 c = hips ? new Vector3(hips.position.x, 0.95f, hips.position.z) : new Vector3(0, 0.95f, 0);
                float ang = 25 + 12 * Mathf.Sin(frame * 0.01f);
                camGo.transform.position = c + Quaternion.Euler(6, ang, 0) * new Vector3(0, 0, 4.2f);
                camGo.transform.LookAt(c);
                cam.Render(); RenderTexture.active = rt; tex.ReadPixels(new Rect(0, 0, W, H), 0, 0); tex.Apply();
                File.WriteAllBytes(Path.Combine(outDir, $"f{frame:00000}.png"), tex.EncodeToPNG());
                labels.AppendLine($"{frame},{name}");
                frame++;
            }
            graph.Destroy();
        }
        File.WriteAllText(Path.Combine(outDir, "labels.csv"), labels.ToString());
        Debug.Log($"[Reel] {frame} frames, {order.Length} clips -> {outDir}");
    }
}
