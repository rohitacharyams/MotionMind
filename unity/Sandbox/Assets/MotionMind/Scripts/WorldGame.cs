using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;

/// "Where on Earth" mode: you're dropped at a random real place (OpenStreetMap layout), hunt 3 glowing clues,
/// then pin your guess on the world map. Score = up to 5000 per round, falling off with distance.
public class WorldGame : MonoBehaviour
{
    public CityBuilder city; public ParkourController hero; public OrbitCamera cam;
    public Material clueMat;
    const int RoundsPerGame = 5;

    // ---- state ----
    List<string> deck; LocationData loc; int round, total, found; readonly List<GameObject> clues = new();
    enum Phase { Menu, Explore, Guess, Result, Final } Phase phase;

    // ---- ui ----
    Font font; RectTransform canvas;
    GameObject menu, hud, mapPanel, resultPanel, clueCard;
    Text roundText, scoreText, objective, clueText, arrowText, resultText, finalText, menuBest;
    RawImage map; RectTransform guessPin, truePin; Vector2? guess; Button guessBtn;
    // ---- input ----
    int stickFinger = -1, lookFinger = -1; Vector2 stickOrigin; bool jumpTap; RectTransform ring, knob;

    void Start()
    {
        font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        BuildUI();
        ShowMenu();
    }

    // ================= flow =================
    void ShowMenu()
    {
        phase = Phase.Menu; Set(menu);
        menuBest.text = $"Best score: {PlayerPrefs.GetInt("best", 0):N0}   |   {Index().Length} real places and growing";
    }

    static string[] Index() => JsonUtility.FromJson<LocationIndex>(Resources.Load<TextAsset>("Locations/index").text).ids;

    void NewGame()
    {
        deck = Index().OrderBy(_ => Random.value).Take(RoundsPerGame).ToList();
        round = 0; total = 0; NextRound();
    }

    void NextRound()
    {
        if (round >= deck.Count) { Final(); return; }
        loc = LocationData.Load(deck[round]); round++;
        city.Build(loc);
        // spawn on a street 30-90 m from the landmark so the first view is a real street, not a wall
        var spots = city.roadPoints.Where(p => { float d = Vector3.Distance(p, city.landmark.center); return d > 30 && d < 90; }).ToList();
        Vector3 spawn = spots.Count > 0 ? spots[Random.Range(0, spots.Count)] : city.roadPoints[0];
        hero.Teleport(spawn + Vector3.up * 0.2f); hero.checkpoint = spawn + Vector3.up * 0.2f;
        hero.transform.rotation = Quaternion.LookRotation(Flat(city.landmark.center - spawn));
        cam.yaw = hero.transform.eulerAngles.y;
        PlaceClues(spawn);
        found = 0; guess = null;
        phase = Phase.Explore; Set(hud);
        roundText.text = $"Round {round}/{deck.Count}"; scoreText.text = $"{total:N0} pts";
        objective.text = "Where on Earth are you?  Find the 3 glowing clues.";
        Card($"Round {round}\n\nYou've been dropped somewhere in the world.\nExplore, find 3 clues, then guess on the map.");
    }

    void PlaceClues(Vector3 spawn)
    {
        foreach (var c in clues) Destroy(c); clues.Clear();
        var pool = city.roadPoints.Where(p => { float d = Vector3.Distance(p, spawn); return d > 18 && d < 110; }).OrderBy(_ => Random.value).ToList();
        for (int i = 0; i < 3; i++)
        {
            Vector3 p = pool.Count > 0 ? pool.Where(q => clues.All(c => Vector3.Distance(c.transform.position, q) > 20)).DefaultIfEmpty(pool[0]).First() : spawn + Random.insideUnitSphere * 25;
            p.y = 1.2f; pool.Remove(new Vector3(p.x, 0, p.z));
            var g = GameObject.CreatePrimitive(PrimitiveType.Sphere); g.name = "Clue" + i; g.transform.position = p; g.transform.localScale = Vector3.one * 0.6f;
            g.GetComponent<Renderer>().sharedMaterial = clueMat; g.GetComponent<Collider>().isTrigger = true; g.transform.localScale *= 1;
            var l = new GameObject("Glow").AddComponent<Light>(); l.transform.SetParent(g.transform, false); l.type = LightType.Point; l.color = new Color(1f, 0.8f, 0.3f); l.range = 7; l.intensity = 3;
            var beam = GameObject.CreatePrimitive(PrimitiveType.Cylinder); Destroy(beam.GetComponent<Collider>());
            beam.transform.SetParent(g.transform, false); beam.transform.localPosition = new Vector3(0, 20, 0); beam.transform.localScale = new Vector3(0.15f, 20, 0.15f);
            beam.GetComponent<Renderer>().sharedMaterial = clueMat;
            var pick = g.AddComponent<CluePickup>(); pick.index = i; pick.game = this;
            clues.Add(g);
        }
    }

    public void Collected(int i, GameObject g)
    {
        if (phase != Phase.Explore) return;
        clues.Remove(g); Destroy(g); found++;
        Card($"CLUE {found}/3\n\n{loc.clues[Mathf.Min(i, loc.clues.Length - 1)]}");
        if (found >= 3) objective.text = "All clues found!  Tap  GUESS  when you're ready.";
        else objective.text = $"Clues {found}/3 - follow the arrow.";
    }

    void OpenMap()
    {
        if (phase != Phase.Explore) return;
        phase = Phase.Guess; guess = null; Set(mapPanel); guessPin.gameObject.SetActive(false); truePin.gameObject.SetActive(false);
        guessBtn.interactable = false;
        clueText.text = "";
    }

    void SubmitGuess()
    {
        if (guess == null) return;
        Vector2 g = guess.Value; // (lon, lat)
        double km = Haversine(g.y, g.x, loc.lat, loc.lon);
        int pts = Mathf.RoundToInt(5000f * Mathf.Exp(-(float)km / 1500f));
        pts = Mathf.RoundToInt(pts * (0.6f + 0.4f * found / 3f));   // clues found boost the round
        total += pts;
        truePin.gameObject.SetActive(true); truePin.anchoredPosition = MapPos(loc.lon, loc.lat);
        phase = Phase.Result; resultPanel.SetActive(true);
        resultText.text = $"{loc.name}\n{loc.city}\n\nYou were {km:N0} km away\n+{pts:N0} points";
    }

    void Final()
    {
        phase = Phase.Final; Set(menu); menu.SetActive(false); resultPanel.SetActive(false);
        int best = Mathf.Max(total, PlayerPrefs.GetInt("best", 0)); PlayerPrefs.SetInt("best", best);
        finalText.transform.parent.gameObject.SetActive(true);
        finalText.text = $"GAME OVER\n\n{total:N0} points\nBest {best:N0}\n\nTap to play again";
    }

    static double Haversine(double la1, double lo1, double la2, double lo2)
    {
        double r = 6371, dla = (la2 - la1) * Mathf.Deg2Rad, dlo = (lo2 - lo1) * Mathf.Deg2Rad;
        double a = System.Math.Sin(dla / 2) * System.Math.Sin(dla / 2) + System.Math.Cos(la1 * Mathf.Deg2Rad) * System.Math.Cos(la2 * Mathf.Deg2Rad) * System.Math.Sin(dlo / 2) * System.Math.Sin(dlo / 2);
        return r * 2 * System.Math.Atan2(System.Math.Sqrt(a), System.Math.Sqrt(1 - a));
    }

    // ================= per frame =================
    void Update()
    {
        Vector2 stick = Vector2.zero; bool run = false, jump = jumpTap; jumpTap = false;
        if (phase == Phase.Explore)
        {
#if UNITY_EDITOR || UNITY_STANDALONE
            stick = new Vector2(Input.GetAxisRaw("Horizontal"), Input.GetAxisRaw("Vertical"));
            run = Input.GetKey(KeyCode.LeftShift); jump |= Input.GetKeyDown(KeyCode.Space);
            if (Input.GetMouseButton(1)) cam.Look(new Vector2(Input.GetAxis("Mouse X"), Input.GetAxis("Mouse Y")) * 6f);
            cam.Zoom(-Input.mouseScrollDelta.y * 0.6f);
            if (Input.GetKeyDown(KeyCode.M)) OpenMap();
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
                    float r = Screen.height * 0.09f; Vector2 d = Vector2.ClampMagnitude(t.position - stickOrigin, r);
                    stick = d / r; run = d.magnitude > r * 0.92f; if (end) stickFinger = -1;
                }
                else if (t.fingerId == lookFinger) { cam.Look(t.deltaPosition * 0.22f); if (end) lookFinger = -1; }
            }
            ring.gameObject.SetActive(stickFinger >= 0);
            if (stickFinger >= 0) { ring.position = stickOrigin; knob.anchoredPosition = stick * 60f; }

            // compass to the nearest clue
            var near = clues.OrderBy(c => (c.transform.position - hero.transform.position).sqrMagnitude).FirstOrDefault();
            if (near)
            {
                Vector3 d = near.transform.position - hero.transform.position; d.y = 0;
                float ang = Vector3.SignedAngle(Flat(cam.transform.forward), d, Vector3.up);
                string arrow = ang < -112 || ang > 112 ? "v" : ang < -67 ? "<" : ang > 67 ? ">" : ang < -22 ? "^<" : ang > 22 ? "^>" : "^";
                arrowText.text = $"{arrow}   clue {d.magnitude:0} m";
            }
            else arrowText.text = "";
            foreach (var c in clues) c.transform.Rotate(0, 90 * Time.deltaTime, 0);
        }
        hero.Input(stick, run, jump);
    }

    // ================= UI =================
    void BuildUI()
    {
        var go = new GameObject("UI", typeof(RectTransform)); canvas = go.GetComponent<RectTransform>();
        var c = go.AddComponent<Canvas>(); c.renderMode = RenderMode.ScreenSpaceOverlay; c.sortingOrder = 10;
        var s = go.AddComponent<CanvasScaler>(); s.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize; s.referenceResolution = new Vector2(1920, 1080); s.matchWidthOrHeight = 1;
        go.AddComponent<GraphicRaycaster>();

        // ---- main menu ----
        menu = Panel(canvas, "Menu", new Color(0.03f, 0.05f, 0.08f, 0.82f), Vector2.zero, Vector2.one).gameObject;
        Txt(menu.transform, "WHERE ON EARTH", 120, FontStyle.Bold, new Vector2(0.5f, 0.72f), new Vector2(1600, 160));
        Txt(menu.transform, "Dropped into a real place. Explore it. Find the clues. Pin it on the map.", 40, FontStyle.Normal, new Vector2(0.5f, 0.6f), new Vector2(1600, 80)).color = new Color(1, 1, 1, 0.75f);
        Btn(menu.transform, "PLAY", new Vector2(0.5f, 0.42f), new Vector2(520, 130), new Color(0.95f, 0.66f, 0.18f), NewGame, 60);
        menuBest = Txt(menu.transform, "", 34, FontStyle.Normal, new Vector2(0.5f, 0.28f), new Vector2(1400, 60));
        Txt(menu.transform, "Move: left thumb / WASD   Look: right thumb / right-mouse   Jump: button / Space   Map: M", 28, FontStyle.Normal, new Vector2(0.5f, 0.12f), new Vector2(1800, 50)).color = new Color(1, 1, 1, 0.5f);

        // ---- exploring hud ----
        hud = new GameObject("HUD", typeof(RectTransform)); var hr = hud.GetComponent<RectTransform>(); hr.SetParent(canvas, false); Stretch(hr);
        var top = Panel(hr, "TopBar", new Color(0, 0, 0, 0.45f), new Vector2(0, 1), new Vector2(1, 1)); top.offsetMin = new Vector2(0, -110);
        roundText = Txt(top, "", 40, FontStyle.Bold, new Vector2(0.08f, 0.5f), new Vector2(400, 80));
        objective = Txt(top, "", 38, FontStyle.Normal, new Vector2(0.5f, 0.5f), new Vector2(1100, 80));
        scoreText = Txt(top, "", 40, FontStyle.Bold, new Vector2(0.92f, 0.5f), new Vector2(400, 80));
        arrowText = Txt(hr, "", 44, FontStyle.Bold, new Vector2(0.5f, 0.82f), new Vector2(700, 70)); arrowText.color = new Color(1f, 0.85f, 0.4f);
        Btn(hr, "GUESS", new Vector2(1, 1), new Vector2(260, 100), new Color(0.95f, 0.66f, 0.18f), OpenMap, 42).anchoredPosition = new Vector2(-170, -180);
        var jb = Btn(hr, "JUMP", new Vector2(1, 0), new Vector2(220, 220), new Color(1, 1, 1, 0.2f), null, 40); jb.anchoredPosition = new Vector2(-190, 190);
        var et = jb.gameObject.AddComponent<EventTrigger>(); var e = new EventTrigger.Entry { eventID = EventTriggerType.PointerDown }; e.callback.AddListener(_ => jumpTap = true); et.triggers.Add(e);
        Txt(hr, "Map data (c) OpenStreetMap contributors", 22, FontStyle.Normal, new Vector2(0.5f, 0), new Vector2(800, 40)).rectTransform.anchoredPosition = new Vector2(0, 24);
        ring = Panel(hr, "Stick", new Color(1, 1, 1, 0.12f), Vector2.zero, Vector2.zero); ring.sizeDelta = new Vector2(220, 220);
        knob = Panel(ring, "Knob", new Color(1, 1, 1, 0.4f), new Vector2(0.5f, 0.5f), new Vector2(0.5f, 0.5f)); knob.sizeDelta = new Vector2(100, 100);
        ring.GetComponent<Image>().raycastTarget = false; knob.GetComponent<Image>().raycastTarget = false; ring.gameObject.SetActive(false);

        clueCard = Panel(hr, "Card", new Color(0.05f, 0.06f, 0.1f, 0.9f), new Vector2(0.5f, 0.5f), new Vector2(0.5f, 0.5f)).gameObject;
        clueCard.GetComponent<RectTransform>().sizeDelta = new Vector2(1100, 460);
        clueText = Txt(clueCard.transform, "", 44, FontStyle.Normal, new Vector2(0.5f, 0.58f), new Vector2(1000, 340));
        Btn(clueCard.transform, "OK", new Vector2(0.5f, 0.13f), new Vector2(240, 80), new Color(0.95f, 0.66f, 0.18f), () => clueCard.SetActive(false), 36);

        // ---- guess map ----
        mapPanel = Panel(canvas, "Map", new Color(0.02f, 0.03f, 0.05f, 0.95f), Vector2.zero, Vector2.one).gameObject;
        Txt(mapPanel.transform, "Tap where you think you are", 46, FontStyle.Bold, new Vector2(0.5f, 0.94f), new Vector2(1400, 80));
        var mr = new GameObject("World", typeof(RectTransform), typeof(RawImage)).GetComponent<RectTransform>(); mr.SetParent(mapPanel.transform, false);
        mr.anchorMin = mr.anchorMax = new Vector2(0.5f, 0.5f); mr.sizeDelta = new Vector2(1640, 820); mr.anchoredPosition = new Vector2(0, 0);
        map = mr.GetComponent<RawImage>(); map.texture = Resources.Load<Texture2D>("worldmap");
        var mt = mr.gameObject.AddComponent<EventTrigger>(); var me = new EventTrigger.Entry { eventID = EventTriggerType.PointerClick };
        me.callback.AddListener(d => MapClick((PointerEventData)d)); mt.triggers.Add(me);
        guessPin = Pin(mr, new Color(0.2f, 0.75f, 1f)); truePin = Pin(mr, new Color(1f, 0.3f, 0.25f));
        guessBtn = Btn(mapPanel.transform, "CONFIRM GUESS", new Vector2(0.5f, 0.05f), new Vector2(520, 90), new Color(0.95f, 0.66f, 0.18f), SubmitGuess, 38).GetComponent<Button>();
        Btn(mapPanel.transform, "BACK", new Vector2(0.08f, 0.94f), new Vector2(200, 80), new Color(1, 1, 1, 0.15f), () => { if (phase == Phase.Guess) { phase = Phase.Explore; Set(hud); } }, 32);

        resultPanel = Panel(mapPanel.GetComponent<RectTransform>(), "Result", new Color(0.05f, 0.06f, 0.1f, 0.92f), new Vector2(0.5f, 0.5f), new Vector2(0.5f, 0.5f)).gameObject;
        resultPanel.GetComponent<RectTransform>().sizeDelta = new Vector2(820, 520); resultPanel.GetComponent<RectTransform>().anchoredPosition = new Vector2(0, 40);
        resultText = Txt(resultPanel.transform, "", 46, FontStyle.Normal, new Vector2(0.5f, 0.6f), new Vector2(780, 380));
        Btn(resultPanel.transform, "NEXT PLACE", new Vector2(0.5f, 0.12f), new Vector2(420, 90), new Color(0.95f, 0.66f, 0.18f), () => { resultPanel.SetActive(false); NextRound(); }, 38);
        resultPanel.SetActive(false);

        var fin = Panel(canvas, "Final", new Color(0.03f, 0.05f, 0.08f, 0.9f), Vector2.zero, Vector2.one);
        finalText = Txt(fin, "", 72, FontStyle.Bold, new Vector2(0.5f, 0.5f), new Vector2(1400, 800));
        var fb = fin.gameObject.AddComponent<Button>(); fb.onClick.AddListener(() => { fin.gameObject.SetActive(false); ShowMenu(); });
        fin.gameObject.SetActive(false);

        new GameObject("EventSystem", typeof(EventSystem), typeof(StandaloneInputModule));
    }

    void MapClick(PointerEventData d)
    {
        if (phase != Phase.Guess) return;
        var r = map.rectTransform;
        RectTransformUtility.ScreenPointToLocalPointInRectangle(r, d.position, d.pressEventCamera, out var lp);
        float u = lp.x / r.rect.width + 0.5f, v = lp.y / r.rect.height + 0.5f;
        guess = new Vector2(u * 360 - 180, v * 180 - 90);
        guessPin.gameObject.SetActive(true); guessPin.anchoredPosition = lp; guessBtn.interactable = true;
    }
    Vector2 MapPos(float lon, float lat) { var r = map.rectTransform.rect; return new Vector2((lon + 180) / 360 * r.width - r.width / 2, (lat + 90) / 180 * r.height - r.height / 2); }

    void Card(string s) { clueText.text = s; clueCard.SetActive(true); }
    void Set(GameObject show) { foreach (var g in new[] { menu, hud, mapPanel }) g.SetActive(g == show); if (show == hud) clueCard.SetActive(clueCard.activeSelf); }
    static Vector3 Flat(Vector3 v) { v.y = 0; return v.sqrMagnitude < 1e-6f ? Vector3.forward : v.normalized; }

    RectTransform Panel(RectTransform parent, string n, Color c, Vector2 aMin, Vector2 aMax)
    {
        var r = new GameObject(n, typeof(RectTransform), typeof(Image)).GetComponent<RectTransform>(); r.SetParent(parent, false);
        r.anchorMin = aMin; r.anchorMax = aMax; r.offsetMin = r.offsetMax = Vector2.zero; r.GetComponent<Image>().color = c; return r;
    }
    RectTransform Panel(Transform parent, string n, Color c, Vector2 aMin, Vector2 aMax) => Panel((RectTransform)parent, n, c, aMin, aMax);
    static void Stretch(RectTransform r) { r.anchorMin = Vector2.zero; r.anchorMax = Vector2.one; r.offsetMin = r.offsetMax = Vector2.zero; }
    Text Txt(Transform parent, string s, int size, FontStyle st, Vector2 anchor, Vector2 sz)
    {
        var t = new GameObject("Text", typeof(RectTransform), typeof(Text)).GetComponent<Text>(); t.transform.SetParent(parent, false);
        t.font = font; t.fontSize = size; t.fontStyle = st; t.text = s; t.alignment = TextAnchor.MiddleCenter; t.color = Color.white; t.raycastTarget = false;
        t.gameObject.AddComponent<Shadow>().effectDistance = new Vector2(2, -2);
        var r = t.rectTransform; r.anchorMin = r.anchorMax = anchor; r.sizeDelta = sz; r.anchoredPosition = Vector2.zero; return t;
    }
    RectTransform Btn(Transform parent, string s, Vector2 anchor, Vector2 size, Color c, UnityEngine.Events.UnityAction a, int fs)
    {
        var r = Panel(parent, "Btn " + s, c, anchor, anchor); r.sizeDelta = size;
        var b = r.gameObject.AddComponent<Button>(); if (a != null) b.onClick.AddListener(a);
        var t = Txt(r, s, fs, FontStyle.Bold, new Vector2(0.5f, 0.5f), size); return r;
    }
    RectTransform Pin(RectTransform parent, Color c)
    {
        var r = Panel(parent, "Pin", c, new Vector2(0.5f, 0.5f), new Vector2(0.5f, 0.5f)); r.sizeDelta = new Vector2(26, 26); r.GetComponent<Image>().raycastTarget = false;
        r.gameObject.SetActive(false); return r;
    }
}
