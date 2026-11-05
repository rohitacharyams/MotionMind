using System.Collections;
using System.IO;
using System.Linq;
using System.Text;
using UnityEngine;

/// Automated playtester, only active with a command-line flag:
///   -autoplay              play a full solo game
///   -autohost / -autojoin <ip>   2-player co-op test
/// Walks the hero to every clue with the real controller, guesses, screenshots each stage, logs errors, quits.
public class AutoPlay : MonoBehaviour
{
    WorldGame g; readonly StringBuilder log = new(); int errors; string tag = "solo", outDir;

    void Start()
    {
        var args = System.Environment.GetCommandLineArgs();
        bool solo = args.Contains("-autoplay"), host = args.Contains("-autohost"); int j = System.Array.IndexOf(args, "-autojoin");
        if (!solo && !host && j < 0) { Destroy(this); return; }
        tag = solo ? "solo" : host ? "host" : "join";
        outDir = Path.Combine(Application.dataPath, "..", "autoplay"); Directory.CreateDirectory(outDir);
        Application.logMessageReceived += (m, st, t) =>
        {
            if (t is LogType.Error or LogType.Exception or LogType.Assert) { errors++; log.AppendLine($"!! {t}: {m}\n{st}"); }
            else if (m.StartsWith("[")) log.AppendLine(m);
        };
        g = FindFirstObjectByType<WorldGame>(); g.botControl = true;
        StartCoroutine(Run(solo, host, j >= 0 ? args[j + 1] : null));
    }

    IEnumerator Run(bool solo, bool host, string ip)
    {
        yield return new WaitForSeconds(1.5f);
        Shot("0_menu");
        if (solo) g.TestSolo();
        else if (host)
        {
            g.net.Host();
            float t = 0; while (Unity.Netcode.NetworkManager.Singleton.ConnectedClientsIds.Count < 2 && (t += Time.deltaTime) < 60) yield return null;
            Note($"players connected: {Unity.Netcode.NetworkManager.Singleton.ConnectedClientsIds.Count}");
            Shot("0_lobby");
            yield return new WaitForSeconds(1);
            CoopSession.Instance.StartForAll();
        }
        else { g.net.Join(ip); }

        float wait = 0; while (g.PhaseName != "Explore" && (wait += Time.deltaTime) < 90) yield return null;
        if (g.PhaseName != "Explore") { Note("FAIL: game never started"); Finish(); yield break; }

        for (int r = 1; r <= 5; r++)
        {
            yield return new WaitForSeconds(1.0f);
            g.TestCloseCard();
            Note($"round {g.Round}: {g.Current.name} - clues {g.Clues.Count}, hero at {g.hero.transform.position}");
            yield return null; Shot($"{r}_a_start");
            // walk to clues with the real controller (stick input toward each clue); host takes clue 0, joiner the rest
            var order = g.Clues.ToList();
            if (tag == "host") order = order.Take(1).ToList(); else if (tag == "join") order = order.Skip(1).ToList();
            foreach (var c in order)
            {
                if (!c) continue;
                float t = 0; Vector3 last = g.hero.transform.position; float stuck = 0, nextLog = 0;
                while (c && g.hero && (t += Time.deltaTime) < 45)
                {
                    if (t > nextLog && r == 1) { nextLog += 3; Note($"    t={t:0} {g.hero.Debug}"); }
                    Vector3 d = c.transform.position - g.hero.transform.position; d.y = 0;
                    if (d.magnitude < 0.3f) break;
                    // convert the world direction into camera-relative stick input
                    Vector3 f = Vector3.ProjectOnPlane(g.cam.transform.forward, Vector3.up).normalized, rgt = Vector3.Cross(Vector3.up, f);
                    Vector2 stick = new(Vector3.Dot(d.normalized, rgt), Vector3.Dot(d.normalized, f));
                    g.hero.Input(stick.normalized, d.magnitude > 6, false);
                    stuck = Vector3.Distance(last, g.hero.transform.position) < 0.02f ? stuck + Time.deltaTime : 0; last = g.hero.transform.position;
                    if (stuck > 0.6f) { g.hero.Input(stick.normalized, true, true); stuck = 0; }   // hop over a kerb/obstacle
                    yield return null;
                }
                if (c) { Note($"  could not reach clue at {c.transform.position} (walked {t:0}s) - teleporting"); g.hero.Teleport(c.transform.position + Vector3.down * 1.1f); yield return new WaitForSeconds(0.5f); }
                else Note($"  clue reached in {t:0.0}s");
                g.hero.Input(Vector2.zero, false, false);
                yield return new WaitForSeconds(0.4f);
                g.TestCloseCard();
                if (c == order[0]) Shot($"{r}_b_walking");
            }
            if (tag != "solo") { float t2 = 0; while (g.Found < 3 && (t2 += Time.deltaTime) < 60) yield return null; }
            Note($"  clues found: {g.Found}/3");
            g.TestOpenMap(); yield return new WaitForSeconds(0.5f);
            var L = g.Current; g.TestGuess(L.lon + Random.Range(-8f, 8f), L.lat + Random.Range(-5f, 5f));
            yield return new WaitForSeconds(tag == "solo" ? 0.6f : 3f);
            Shot($"{r}_c_result");
            Note($"  score after round: {g.Total}");
            if (tag == "join") { int now = g.Round; float t3 = 0; while (g.Round == now && g.PhaseName != "Final" && (t3 += Time.deltaTime) < 60) yield return null; }
            else g.TestNext();
            yield return new WaitForSeconds(1.5f);
            if (g.PhaseName == "Final") break;
        }
        yield return new WaitForSeconds(1); Shot("9_final");
        Note($"final phase {g.PhaseName}, total {g.Total}");
        Finish();
    }

    void Note(string s) { log.AppendLine(s); Debug.Log("[AutoPlay] " + s); }
    void Shot(string n) => ScreenCapture.CaptureScreenshot(Path.Combine(outDir, $"{tag}_{n}.png"));
    void Finish()
    {
        log.AppendLine($"ERRORS: {errors}");
        File.WriteAllText(Path.Combine(outDir, $"{tag}_report.txt"), log.ToString());
        StartCoroutine(Quit());
    }
    IEnumerator Quit() { yield return new WaitForSeconds(2); Application.Quit(); }
}
