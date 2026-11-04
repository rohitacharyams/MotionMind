using System.Collections;
using UnityEngine;
using UnityEngine.UI;

/// HUD: talk box at the bottom, speech bubble, a short list of things to try, and server settings.
/// Built in code so the scene stays reproducible from SandboxBuilder.
public class SandboxUI : MonoBehaviour
{
    public HeroBrain brain;
    InputField input; Text bubble; GameObject help, settings; Coroutine hideBubble;
    Font font;

    static readonly string[] Ideas = {
        "walk forward 5 meters", "pick up the crate", "drop it", "push the car",
        "run to the bench", "wave", "sit down", "go left 3 then pick up the box" };

    void Start()
    {
        font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        var canvas = gameObject.AddComponent<Canvas>(); canvas.renderMode = RenderMode.ScreenSpaceOverlay;
        var scaler = gameObject.AddComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize; scaler.referenceResolution = new Vector2(1920, 1080); scaler.matchWidthOrHeight = 1f;
        gameObject.AddComponent<GraphicRaycaster>();

        // bottom talk bar
        var bar = Panel("TalkBar", transform, new Color(0, 0, 0, 0.55f));
        Anchor(bar, new Vector2(0.5f, 0), new Vector2(0.5f, 0), new Vector2(0, 40), new Vector2(1100, 96));
        input = MakeInput(bar, "Tell her what to do...  e.g. \"pick up the crate\"");
        Anchor(input.GetComponent<RectTransform>(), Vector2.zero, Vector2.one, Vector2.zero, Vector2.zero, new Vector2(24, 12), new Vector2(-200, -12));
        input.onEndEdit.AddListener(v => { if (!Input.GetKey(KeyCode.Escape)) Send(v); });   // Enter / phone "Done"
        var go = Button(bar, "Go", () => Send(input.text), new Color(0.13f, 0.78f, 0.55f));
        Anchor(go, new Vector2(1, 0.5f), new Vector2(1, 0.5f), new Vector2(-96, 0), new Vector2(160, 72));

        bubble = Label(transform, "", 40, TextAnchor.MiddleCenter);
        var bub = bubble.rectTransform; Anchor(bub, new Vector2(0.5f, 0), new Vector2(0.5f, 0), new Vector2(0, 190), new Vector2(1100, 120));
        bubble.gameObject.AddComponent<Shadow>().effectDistance = new Vector2(2, -2);

        // top-left: what can I do here?
        var hb = Button(transform, "?  What can I say", () => help.SetActive(!help.activeSelf), new Color(0, 0, 0, 0.55f));
        Anchor(hb, new Vector2(0, 1), new Vector2(0, 1), new Vector2(190, -60), new Vector2(340, 72));
        help = Panel("Help", transform, new Color(0.04f, 0.05f, 0.07f, 0.88f)).gameObject;
        Anchor(help.GetComponent<RectTransform>(), new Vector2(0, 1), new Vector2(0, 1), new Vector2(330, -470), new Vector2(620, 700));
        var head = Label(help.transform, "MOVE: left thumb (drag)   LOOK: right thumb   ZOOM: pinch\n\nOr tap a command:", 30, TextAnchor.UpperLeft);
        Anchor(head.rectTransform, new Vector2(0, 1), new Vector2(1, 1), new Vector2(0, -80), new Vector2(-48, 140));
        for (int i = 0; i < Ideas.Length; i++)
        {
            string t = Ideas[i];
            var b = Button(help.transform, t, () => { Send(t); help.SetActive(false); }, new Color(1, 1, 1, 0.1f));
            Anchor(b, new Vector2(0.5f, 1), new Vector2(0.5f, 1), new Vector2(0, -180 - i * 62), new Vector2(560, 54));
        }

        var sb = Button(transform, "Server", () => settings.SetActive(!settings.activeSelf), new Color(0, 0, 0, 0.55f));
        Anchor(sb, new Vector2(1, 1), new Vector2(1, 1), new Vector2(-110, -60), new Vector2(180, 72));
        settings = Panel("Settings", transform, new Color(0, 0, 0, 0.85f)).gameObject;
        Anchor(settings.GetComponent<RectTransform>(), new Vector2(1, 1), new Vector2(1, 1), new Vector2(-420, -160), new Vector2(800, 90));
        var url = MakeInput(settings.GetComponent<RectTransform>(), "http://PC-IP:8780");
        url.text = brain.server;
        Anchor(url.GetComponent<RectTransform>(), Vector2.zero, Vector2.one, Vector2.zero, Vector2.zero, new Vector2(12, 10), new Vector2(-12, -10));
        url.onEndEdit.AddListener(v => { brain.server = v.TrimEnd('/'); PlayerPrefs.SetString("server", brain.server); });
        settings.SetActive(false);

        brain.Said += Say;
        Say("Hi! Move me with your left thumb, or tell me what to do below.");
        help.SetActive(true);
    }

    void Send(string t)
    {
        if (string.IsNullOrWhiteSpace(t)) return;
        Say("\u201c" + t + "\u201d");
        brain.Command(t);
        input.text = "";
    }

    void Say(string s)
    {
        bubble.text = s;
        if (hideBubble != null) StopCoroutine(hideBubble);
        hideBubble = StartCoroutine(Hide());
    }
    IEnumerator Hide() { yield return new WaitForSeconds(5f); bubble.text = ""; }

    // ---- tiny uGUI helpers ----
    RectTransform Panel(string n, Transform parent, Color c)
    {
        var g = new GameObject(n, typeof(RectTransform), typeof(Image)); g.transform.SetParent(parent, false);
        g.GetComponent<Image>().color = c; return g.GetComponent<RectTransform>();
    }
    Text Label(Transform parent, string s, int size, TextAnchor a)
    {
        var g = new GameObject("Text", typeof(RectTransform), typeof(Text)); g.transform.SetParent(parent, false);
        var t = g.GetComponent<Text>(); t.font = font; t.fontSize = size; t.text = s; t.alignment = a; t.color = Color.white;
        t.horizontalOverflow = HorizontalWrapMode.Wrap; t.raycastTarget = false; return t;
    }
    RectTransform Button(Transform parent, string s, UnityEngine.Events.UnityAction a, Color c)
    {
        var r = Panel("Button", parent, c); var b = r.gameObject.AddComponent<Button>(); b.onClick.AddListener(a);
        var t = Label(r, s, 30, TextAnchor.MiddleCenter); Anchor(t.rectTransform, Vector2.zero, Vector2.one, Vector2.zero, Vector2.zero);
        return r;
    }
    InputField MakeInput(RectTransform parent, string hint)
    {
        var r = Panel("Input", parent, new Color(1, 1, 1, 0.08f)); var f = r.gameObject.AddComponent<InputField>();
        var t = Label(r, "", 34, TextAnchor.MiddleLeft); t.supportRichText = false;
        Anchor(t.rectTransform, Vector2.zero, Vector2.one, Vector2.zero, Vector2.zero, new Vector2(20, 0), new Vector2(-20, 0));
        var h = Label(r, hint, 34, TextAnchor.MiddleLeft); h.color = new Color(1, 1, 1, 0.45f);
        Anchor(h.rectTransform, Vector2.zero, Vector2.one, Vector2.zero, Vector2.zero, new Vector2(20, 0), new Vector2(-20, 0));
        f.textComponent = t; f.placeholder = h; f.lineType = InputField.LineType.SingleLine;
        return f;
    }
    static void Anchor(RectTransform r, Vector2 min, Vector2 max, Vector2 pos, Vector2 size)
    { r.anchorMin = min; r.anchorMax = max; r.anchoredPosition = pos; r.sizeDelta = size; }
    static void Anchor(RectTransform r, Vector2 min, Vector2 max, Vector2 pos, Vector2 size, Vector2 offMin, Vector2 offMax)
    { r.anchorMin = min; r.anchorMax = max; r.offsetMin = offMin; r.offsetMax = offMax; }
}
