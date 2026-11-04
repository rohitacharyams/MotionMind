using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using UnityEngine.Networking;

/// Turns what the player types/says into actions. Simple things ("move forward 5", "pick up the crate")
/// are parsed by the server's rules instantly; anything else goes to the LLM, which can only answer with
/// the same fixed action list - it never moves the body itself.
public class HeroBrain : MonoBehaviour
{
    [Tooltip("MotionMind server. On a phone use the PC's LAN address, e.g. http://192.168.1.20:8780")]
    public string server = "http://127.0.0.1:8780";
    public HeroMotor motor;
    public AnimatorOverrideController overrides;
    public AnimationClip[] emotes;
    public event Action<string> Said;

    [Serializable] class Act { public string @do; public string dir; public float meters; public string target; public string motion; public bool run; }
    [Serializable] class Reply { public Act[] actions; public string say; public string source; }
    [Serializable] class Req { public string text; public string[] objects; public string[] emotes; }

    void Awake() { server = PlayerPrefs.GetString("server", server); }

    public void Command(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return;
        motor.Cancel();
        StopAllCoroutines();
        StartCoroutine(Run(text.Trim()));
    }

    IEnumerator Run(string text)
    {
        var near = FindObjectsByType<Interactable>(FindObjectsSortMode.None)
            .OrderBy(i => (i.transform.position - motor.transform.position).sqrMagnitude).Take(40).ToArray();
        var body = JsonUtility.ToJson(new Req { text = text, objects = near.Select(i => i.label).Distinct().ToArray(),
                                                emotes = emotes.Select(e => e.name).ToArray() });
        using var req = new UnityWebRequest(server + "/api/sandbox/command", "POST");
        req.uploadHandler = new UploadHandlerRaw(System.Text.Encoding.UTF8.GetBytes(body));
        req.downloadHandler = new DownloadHandlerBuffer();
        req.SetRequestHeader("Content-Type", "application/json");
        req.timeout = 30;
        yield return req.SendWebRequest();
        if (req.result != UnityWebRequest.Result.Success) { Said?.Invoke("(Can't reach the MotionMind server - check Settings.)"); yield break; }

        var r = JsonUtility.FromJson<Reply>(req.downloadHandler.text);
        if (!string.IsNullOrEmpty(r.say)) Said?.Invoke(r.say);
        if (r.actions == null || r.actions.Length == 0) { if (string.IsNullOrEmpty(r.say)) Said?.Invoke("Hmm, I'm not sure how to do that."); yield break; }

        foreach (var a in r.actions)
        {
            Interactable obj = string.IsNullOrEmpty(a.target) ? null : near.FirstOrDefault(i => i.label == a.target);
            switch (a.@do)
            {
                case "move": yield return motor.MoveDir(a.dir, a.meters > 0 ? a.meters : 3f, a.run); break;
                case "goto": if (obj) yield return motor.GoTo(obj, a.run); break;
                case "grab": if (obj) yield return motor.Grab(obj); break;
                case "drop": yield return motor.Drop(); break;
                case "push": if (obj) yield return motor.Push(obj); break;
                case "follow": case "stop": break;
                case "climb": Said?.Invoke("I can't climb yet - that move is still being recorded."); break;
                case "emote": yield return motor.Emote(emotes.FirstOrDefault(e => e.name == a.motion), overrides); break;
            }
            if (!string.IsNullOrEmpty(motor.Status)) { Said?.Invoke(motor.Status); yield break; }
        }
    }
}
