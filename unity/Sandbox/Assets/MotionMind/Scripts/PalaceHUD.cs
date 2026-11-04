using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;

/// Mobile: left thumb joystick (edge = run), right side drag = camera, big JUMP button bottom-right.
/// PC: WASD, Shift run, Space jump, right-mouse look, wheel zoom.
/// Also the HUD: level timer, toasts, gate countdown, win panel.
public class PalaceHUD : MonoBehaviour
{
    public ParkourController hero; public OrbitCamera cam; public Gate[] gates; public Goal goal;
    Text toast, timer, gateText; GameObject win; Font font;
    int stickFinger = -1, lookFinger = -1; Vector2 stickOrigin; RectTransform knob, ring;
    bool jumpTap; float start, toastUntil; int deaths; TextMesh[] signs;

    void Start()
    {
        font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        var canvas = gameObject.AddComponent<Canvas>(); canvas.renderMode = RenderMode.ScreenSpaceOverlay;
        var s = gameObject.AddComponent<CanvasScaler>(); s.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize; s.referenceResolution = new Vector2(1920, 1080); s.matchWidthOrHeight = 1;
        gameObject.AddComponent<GraphicRaycaster>();

        timer = Label("0:00", 44, TextAnchor.UpperCenter, new Vector2(0.5f, 1), new Vector2(0, -50), new Vector2(400, 70));
        gateText = Label("", 40, TextAnchor.UpperCenter, new Vector2(0.5f, 1), new Vector2(0, -120), new Vector2(900, 60)); gateText.color = new Color(1f, 0.8f, 0.35f);
        toast = Label("Reach the golden door.  Jump gaps, grab ledges, run along carved walls.", 40, TextAnchor.MiddleCenter, new Vector2(0.5f, 0.72f), Vector2.zero, new Vector2(1500, 120));
        toastUntil = Time.time + 6;
        var hint = Label("Left thumb: move  |  Right: look  |  JUMP: jump / climb / wall-jump\nPC: WASD + Shift, Space, right-mouse", 26, TextAnchor.LowerLeft, new Vector2(0, 0), new Vector2(560, 30), new Vector2(1060, 80));
        hint.color = new Color(1, 1, 1, 0.6f);

        var jb = new GameObject("Jump", typeof(RectTransform), typeof(Image), typeof(Button)).GetComponent<RectTransform>();
        jb.SetParent(transform, false); jb.anchorMin = jb.anchorMax = new Vector2(1, 0); jb.anchoredPosition = new Vector2(-190, 190); jb.sizeDelta = new Vector2(220, 220);
        jb.GetComponent<Image>().color = new Color(1, 1, 1, 0.18f);
        var trig = jb.gameObject.AddComponent<EventTrigger>(); var e = new EventTrigger.Entry { eventID = EventTriggerType.PointerDown };
        e.callback.AddListener(_ => jumpTap = true); trig.triggers.Add(e);
        var jl = Label("JUMP", 40, TextAnchor.MiddleCenter, new Vector2(0.5f, 0.5f), Vector2.zero, new Vector2(220, 220)); jl.transform.SetParent(jb, false); jl.rectTransform.anchoredPosition = Vector2.zero;

        ring = new GameObject("Stick", typeof(RectTransform), typeof(Image)).GetComponent<RectTransform>(); ring.SetParent(transform, false); ring.sizeDelta = new Vector2(220, 220); ring.GetComponent<Image>().color = new Color(1, 1, 1, 0.12f); ring.GetComponent<Image>().raycastTarget = false;
        knob = new GameObject("Knob", typeof(RectTransform), typeof(Image)).GetComponent<RectTransform>(); knob.SetParent(ring, false); knob.sizeDelta = new Vector2(100, 100); knob.GetComponent<Image>().color = new Color(1, 1, 1, 0.4f); knob.GetComponent<Image>().raycastTarget = false;
        ring.gameObject.SetActive(false);

        win = new GameObject("Win", typeof(RectTransform), typeof(Image)).gameObject; var wr = win.GetComponent<RectTransform>(); wr.SetParent(transform, false);
        wr.anchorMin = Vector2.zero; wr.anchorMax = Vector2.one; wr.offsetMin = wr.offsetMax = Vector2.zero; win.GetComponent<Image>().color = new Color(0, 0, 0, 0.7f); win.SetActive(false);

        hero.Toast = Toast;
        foreach (var g in gates) g.Countdown = t => { if (t > 0) gateText.text = $"Gate closes in {t:0.0}s"; else if (gateText.text.StartsWith("Gate")) gateText.text = ""; };
        goal.Reached = Win;
        start = Time.time;
    }

    void Toast(string s) { toast.text = s; toastUntil = Time.time + 2.2f; if (s != "Checkpoint") deaths++; }

    void Win()
    {
        if (win.activeSelf) return;
        win.SetActive(true);
        float t = Time.time - start;
        var l = Label($"THE GOLDEN DOOR\n\nTime {t / 60:0}:{t % 60:00}    Deaths {deaths}\n\nTap to play again", 64, TextAnchor.MiddleCenter, new Vector2(0.5f, 0.5f), Vector2.zero, new Vector2(1400, 600));
        l.transform.SetParent(win.transform, false);
        var b = win.AddComponent<Button>(); b.onClick.AddListener(() => UnityEngine.SceneManagement.SceneManager.LoadScene(0));
    }

    void Update()
    {
        if (signs == null) signs = FindObjectsByType<TextMesh>(FindObjectsSortMode.None);
        TextMesh near = null; float best = 9f;
        foreach (var s in signs) { float d = Vector3.Distance(s.transform.position, hero.transform.position); if (d < best) { best = d; near = s; } }
        foreach (var s in signs) s.gameObject.SetActive(s == near);   // one readable instruction at a time
        if (!win.activeSelf) { float t = Time.time - start; timer.text = $"{(int)(t / 60)}:{(int)(t % 60):00}"; }
        if (Time.time > toastUntil) toast.text = "";

        Vector2 stick = Vector2.zero; bool run = false, jump = jumpTap; jumpTap = false;
#if UNITY_EDITOR || UNITY_STANDALONE
        stick = new Vector2(Input.GetAxisRaw("Horizontal"), Input.GetAxisRaw("Vertical"));
        run = Input.GetKey(KeyCode.LeftShift); jump |= Input.GetKeyDown(KeyCode.Space);
        if (Input.GetMouseButton(1)) cam.Look(new Vector2(Input.GetAxis("Mouse X"), Input.GetAxis("Mouse Y")) * 6f);
        cam.Zoom(-Input.mouseScrollDelta.y * 0.6f);
#endif
        for (int i = 0; i < Input.touchCount; i++)
        {
            var t = Input.GetTouch(i);
            if (t.phase == TouchPhase.Began)
            {
                if (EventSystem.current.IsPointerOverGameObject(t.fingerId)) continue;
                if (t.position.x < Screen.width * 0.45f && stickFinger < 0) { stickFinger = t.fingerId; stickOrigin = t.position; }
                else if (lookFinger < 0) lookFinger = t.fingerId;
            }
            bool end = t.phase is TouchPhase.Ended or TouchPhase.Canceled;
            if (t.fingerId == stickFinger)
            {
                float r = Screen.height * 0.09f;
                Vector2 d = Vector2.ClampMagnitude(t.position - stickOrigin, r); stick = d / r; run = d.magnitude > r * 0.92f;
                if (end) stickFinger = -1;
            }
            else if (t.fingerId == lookFinger) { cam.Look(t.deltaPosition * 0.22f); if (end) lookFinger = -1; }
        }
        ring.gameObject.SetActive(stickFinger >= 0);
        if (stickFinger >= 0) { ring.position = stickOrigin; knob.anchoredPosition = stick * 60f; }
        hero.Input(stick, run, jump);
    }

    Text Label(string s, int size, TextAnchor a, Vector2 anchor, Vector2 pos, Vector2 sz)
    {
        var g = new GameObject("Text", typeof(RectTransform), typeof(Text)); g.transform.SetParent(transform, false);
        var t = g.GetComponent<Text>(); t.font = font; t.fontSize = size; t.alignment = a; t.text = s; t.color = Color.white; t.raycastTarget = false;
        g.AddComponent<Shadow>().effectDistance = new Vector2(2, -2);
        var r = t.rectTransform; r.anchorMin = r.anchorMax = anchor; r.anchoredPosition = pos; r.sizeDelta = sz; return t;
    }
}
