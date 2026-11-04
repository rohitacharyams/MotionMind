using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

/// Renders review screenshots of the palace from fixed viewpoints, with the hero posed mid-run.
/// Unity.exe -batchmode -projectPath unity/Sandbox -executeMethod PalaceShots.Run -quit   (no -nographics)
public static class PalaceShots
{
    public static void Run()
    {
        EditorSceneManager.OpenScene("Assets/MotionMind/Scenes/Palace.unity");
        var hero = GameObject.Find("Hero");
        var cam = Camera.main;
        var run = AssetDatabase.FindAssets("t:AnimationClip", new[] { "Assets/ThirdParty/Rocketbox/Animations" });
        AnimationClip clip = null;
        foreach (var g in run)
            foreach (var o in AssetDatabase.LoadAllAssetsAtPath(AssetDatabase.GUIDToAssetPath(g)))
                if (o is AnimationClip c && c.name == "run_neutral") clip = c;
        Directory.CreateDirectory("Shots");
        var shots = new (string n, Vector3 hero, Vector3 cam)[] {
            ("1_start",  new Vector3(0, 0, 3),       new Vector3(1.8f, 2.0f, -1.5f)),
            ("2_wall",   new Vector3(0, 0, 18),      new Vector3(2.5f, 2.2f, 13f)),
            ("3_course", new Vector3(0, 4.6f, 40),   new Vector3(4.5f, 8.5f, 30f)),
            ("4_blades", new Vector3(0, 4.6f, 52),   new Vector3(2.2f, 6.2f, 47f)),
        };
        var rt = new RenderTexture(1280, 720, 24); cam.targetTexture = rt;
        foreach (var s in shots)
        {
            hero.transform.position = s.hero; hero.transform.rotation = Quaternion.identity;
            if (clip) clip.SampleAnimation(hero, clip.length * 0.3f);
            cam.transform.position = s.cam; cam.transform.LookAt(s.hero + Vector3.up * 1.1f);
            cam.Render();
            RenderTexture.active = rt;
            var tex = new Texture2D(1280, 720, TextureFormat.RGB24, false); tex.ReadPixels(new Rect(0, 0, 1280, 720), 0, 0); tex.Apply();
            File.WriteAllBytes($"Shots/{s.n}.png", tex.EncodeToPNG());
        }
        Debug.Log("[MotionMind] shots done");
    }
}
