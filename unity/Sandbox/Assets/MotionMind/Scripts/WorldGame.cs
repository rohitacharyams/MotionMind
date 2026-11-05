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
    public CoopSession session;
    public CoopNet net;
    public Crowd crowd;
    [HideInInspector] public bool botControl;
    GameObject startBtn;
    public void ShowStartButton(UnityEngine.Events.UnityAction a)
    {
        var b = startBtn.GetComponent<Button>(); b.onClick.RemoveAllListeners(); b.onClick.AddListener(a); startBtn.SetActive(true);
    }
    const int RoundsPerGame = 5;
    public bool Coop { get; private set; }
    int seed, spawnSlot; InputField ipField; Text netStatus; GameObject nextBtn; string board = "";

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

    void NewGame() => StartGame(Random.Range(1, int.MaxValue), false, 0);

    /// solo: random seed. co-op: the host's seed is sent to everyone so all players get the same places and clues.
    /// Every game: places, facts and mystery types this player has NOT seen come first (see History).
    public void StartGame(int s, bool coop, int slot)
    {
        seed = s; Coop = coop; spawnSlot = slot;
        var rng = new System.Random(seed);
        History.Tick();
        // co-op must give every player the same deck, so it uses the seed only; solo avoids this player's repeats
        deck = coop ? Index().OrderBy(_ => rng.Next()).Take(RoundsPerGame).ToList()
                    : History.PickFresh(Index(), id => "place:" + id, RoundsPerGame, rng);
        round = 0; total = 0; NextRound();
    }

    // ---- mystery variety ----
    public enum Mystery { ClueHunt, TimeTrial, FarFlung, Blindfold }
    Mystery mystery; string[] roundFacts; float timeLeft;
    static readonly string[] MysteryIntro = {
        "CLUE HUNT\nFind the 3 glowing clues, then guess where you are.",
        "TIME TRIAL\n90 seconds! Grab what clues you can - then guess fast. Time left = bonus.",
        "FAR-FLUNG CLUES\nThe clues are spread far apart. Explore the whole area.",
        "BLINDFOLD\nThe famous landmark is hidden in fog. Only the streets and clues can help you." };

    void ChooseRoundContent()
    {
        var rng = new System.Random(seed * 31 + round);
        // mystery type: least-recently played kind (co-op: seed only, so everyone matches)
        var kinds = System.Enum.GetValues(typeof(Mystery)).Cast<Mystery>().ToList();
        mystery = Coop ? kinds[rng.Next(kinds.Count)] : History.PickFresh(kinds, k => "mystery:" + k, 1, rng)[0];
        // 3 facts from this place's pool of ~11, freshest first
        var pool = (loc.clues ?? new string[0]).Concat(loc.facts ?? new string[0]).Distinct().ToList();
        roundFacts = (Coop ? pool.OrderBy(_ => rng.Next()).Take(3) : History.PickFresh(pool, f => "fact:" + loc.id + ":" + f.GetHashCode(), 3, rng)).ToArray();
        History.Mark("place:" + loc.id); History.Mark("mystery:" + mystery);
        foreach (var f in roundFacts) History.Mark("fact:" + loc.id + ":" + f.GetHashCode());
        History.Save();
    }

    /// co-op: the network player this device controls becomes the hero
    ParkourController offlineHero;
    public void Bind(ParkourController local)
    {
        if (hero && hero != local) { offlineHero = hero; hero.gameObject.SetActive(false); }
        hero = local; local.cameraRig = cam.transform; cam.target = local.transform;
    }

    /// the host left or the connection dropped: keep playing solo instead of crashing
    public void LostConnection()
    {
        if (!offlineHero) return;
        Vector3 p = hero ? hero.transform.position : offlineHero.transform.position;
        offlineHero.gameObject.SetActive(true); hero = offlineHero; offlineHero = null;
        hero.Teleport(p); cam.target = hero.transform; hero.cameraRig = cam.transform;
        Coop = false; session = null;
        if (phase == Phase.Explore) Card("The host left the game.\nYou can keep playing solo.");
        else if (phase == Phase.Result) nextBtn.SetActive(true);
    }

    // ---- hooks for the automated playtester (AutoPlay.cs) ----
    public IReadOnlyList<GameObject> Clues => clues;
    public string PhaseName => phase.ToString();
    public int Round => round; public int Total => total; public int Found => found;
    public LocationData Current => loc;
    public void TestSolo() => NewGame();
    public void TestOpenMap() => OpenMap();
    public void TestGuess(float lon, float lat) { guess = new Vector2(lon, lat); guessPin.gameObject.SetActive(true); guessPin.anchoredPosition = MapPos(lon, lat); SubmitGuess(); }
    public void TestNext() => Next();
    public void TestCloseCard() => clueCard.SetActive(false);

    public void NetStatus(string s) { if (netStatus) netStatus.text = s; }

    public void NextRound()
    {
        if (round >= deck.Count) { Final(); return; }
        loc = LocationData.Load(deck[round]); round++;
        city.Build(loc);
        ChooseRoundContent();
        if (crowd) crowd.Populate(city, hero.transform, seed * 13 + round);
        Random.InitState(seed * 7919 + round);           // same clues for every player in co-op
        // spawn on an open street outside the landmark, facing it (a different street every visit)
        float r0 = city.landmarkRadius + 12, r1 = city.landmarkRadius + 95;
        var spots = city.roadPoints.Where(p => { float d = Vector3.Distance(p, city.landmarkPos); return d > r0 && d < r1; }).ToList();
        int visits = Coop ? 0 : History.SeenCount("visit:" + loc.id + ":");   // co-op: everyone must get identical clue spots
        if (!Coop) History.Mark($"visit:{loc.id}:{visits}");
        int pick = (Random.Range(0, Mathf.Max(1, spots.Count)) + visits * 7) % Mathf.Max(1, spots.Count);
        Vector3 spawn = spots.Count > 0 ? spots[(pick + spawnSlot * 3) % spots.Count]
                      : city.roadPoints.OrderBy(p => Mathf.Abs(Vector3.Distance(p, city.landmarkPos) - r0)).First();
        hero.Teleport(spawn + Vector3.up * 0.2f); hero.checkpoint = spawn + Vector3.up * 0.2f;
        hero.transform.rotation = Quaternion.LookRotation(Flat(city.landmarkPos - spawn));
        cam.yaw = hero.transform.eulerAngles.y; cam.pitch = 4;
        PlaceClues(Coop ? spots.Count > 0 ? spots[pick] : spawn : spawn);
        found = 0; guess = null; board = "";
        phase = Phase.Explore; Set(hud);
        // blindfold: thick fog hides the landmark skyline; others: normal haze
        RenderSettings.fogMode = FogMode.Linear;
        RenderSettings.fogStartDistance = mystery == Mystery.Blindfold ? 8 : 120;
        RenderSettings.fogEndDistance = mystery == Mystery.Blindfold ? 45 : 380;
        timeLeft = mystery == Mystery.TimeTrial ? 90 : -1;
        roundText.text = $"Round {round}/{deck.Count}"; scoreText.text = $"{total:N0} pts";
        objective.text = "Where on Earth are you?  Find the 3 glowing clues.";
        Card($"Round {round}  -  {MysteryIntro[(int)mystery]}");
    }

    void PlaceClues(Vector3 spawn)
    {
        foreach (var c in clues) Destroy(c); clues.Clear();
        float far = mystery == Mystery.FarFlung ? 40 : 15, maxD = mystery == Mystery.FarFlung ? 110 : 70;
        var pool = city.roadPoints.Where(p => { float d = Vector3.Distance(p, spawn); return d > far && d < maxD; }).OrderBy(_ => Random.value).ToList();
        Vector3 from = spawn;
        for (int i = 0; i < 3; i++)
        {
            // a clue must be walkable in a straight line from the previous one (no building in between), so it can be reached
            var ok = pool.Where(q => clues.All(c => Vector3.Distance(c.transform.position, q) > far) && ClearPath(from, q)).ToList();
            Vector3 p = ok.Count > 0 ? ok[0] : pool.Count > 0 ? pool[0] : spawn + Random.insideUnitSphere * 20;
            from = new Vector3(p.x, 0, p.z);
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

    /// true if nothing taller than a kerb blocks a straight walk between two ground points
    static bool ClearPath(Vector3 a, Vector3 b)
    {
        Vector3 h = Vector3.up * 1.0f;
        return !Physics.SphereCast(a + h, 0.3f, (b - a).normalized, out _, Vector3.Distance(a, b), ~0, QueryTriggerInteraction.Ignore);
    }

    public void Collected(int i, GameObject g)
    {
        if (phase != Phase.Explore) return;
        if (Coop && session) { session.RequestClue(i); return; }    // server decides, then everyone gets it
        ApplyClue(i, null);
    }

    public void ApplyClue(int i, string who)
    {
        var g = clues.FirstOrDefault(c => c && c.GetComponent<CluePickup>().index == i);
        if (!g) return;
        clues.Remove(g); Destroy(g); found++;
        Card($"CLUE {found}/3{(who != null ? "  - found by " + who : "")}\n\n{roundFacts[Mathf.Min(found - 1, roundFacts.Length - 1)]}");
        if (found >= 3) objective.text = "All clues found!  Tap  GUESS  when you're ready.";
        else objective.text = $"Clues {found}/3 - follow the arrow.";
    }

    public void ShowBoard(string text) { board = text; if (phase == Phase.Result) resultText.text = resultBase + "\n\n" + board; }
    string resultBase = "";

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
        if (mystery == Mystery.TimeTrial && timeLeft > 0) pts += Mathf.RoundToInt(timeLeft * 10);   // speed bonus
        if (mystery == Mystery.Blindfold) pts = Mathf.RoundToInt(pts * 1.25f);                       // harder = more points
        total += pts;
        truePin.gameObject.SetActive(true); truePin.anchoredPosition = MapPos(loc.lon, loc.lat);
        phase = Phase.Result; resultPanel.SetActive(true);
        resultBase = $"{loc.name}\n{loc.city}\n\nYou were {km:N0} km away\n+{pts:N0} points";
        resultText.text = resultBase + (board != "" ? "\n\n" + board : "");
        bool canAdvance = !Coop || (session && session.IsHost);
        nextBtn.SetActive(canAdvance);
        if (!canAdvance) resultText.text += "\n\nWaiting for the host...";
        if (Coop && session) session.ReportScore(pts, total);
    }

    void Next()
    {
        resultPanel.SetActive(false);
        if (Coop && session) session.HostNextRound(); else NextRound();
    }

    public void RemoteNextRound() { resultPanel.SetActive(false); NextRound(); }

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
            // pick up a clue by walking within 1.5 m of it (forgiving on a phone)
            var hp = hero.transform.position;
            var hit = clues.FirstOrDefault(c => c && new Vector2(c.transform.position.x - hp.x, c.transform.position.z - hp.z).sqrMagnitude < 1.5f * 1.5f);
            if (hit) Collected(hit.GetComponent<CluePickup>().index, hit);
            if (timeLeft > 0)
            {
                timeLeft -= Time.deltaTime;
                objective.text = $"TIME TRIAL  {Mathf.CeilToInt(timeLeft)}s   -   clues {found}/3";
                if (timeLeft <= 0) { timeLeft = 0; OpenMap(); }
            }
        }
        if (!botControl) hero.Input(stick, run, jump);
    }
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
        Btn(menu.transform, "PLAY SOLO", new Vector2(0.5f, 0.45f), new Vector2(520, 120), new Color(0.95f, 0.66f, 0.18f), NewGame, 54);
        Btn(menu.transform, "HOST CO-OP", new Vector2(0.36f, 0.3f), new Vector2(400, 100), new Color(0.2f, 0.55f, 0.9f), () => { if (net) net.Host(); }, 40);
        Btn(menu.transform, "JOIN", new Vector2(0.64f, 0.3f), new Vector2(400, 100), new Color(0.2f, 0.55f, 0.9f), () => { if (net) net.Join(ipField.text); }, 40);
        startBtn = Btn(menu.transform, "START CO-OP GAME", new Vector2(0.5f, 0.45f), new Vector2(620, 120), new Color(0.2f, 0.75f, 0.45f), null, 48).gameObject; startBtn.SetActive(false);
        var ipR = Panel(menu.transform, "IP", new Color(1, 1, 1, 0.12f), new Vector2(0.64f, 0.21f), new Vector2(0.64f, 0.21f)); ipR.sizeDelta = new Vector2(400, 70);
        ipField = ipR.gameObject.AddComponent<InputField>();
        var ipText = Txt(ipR, "", 34, FontStyle.Normal, new Vector2(0.5f, 0.5f), new Vector2(380, 60)); ipText.supportRichText = false;
        var ipHint = Txt(ipR, "host IP e.g. 192.168.1.20", 28, FontStyle.Italic, new Vector2(0.5f, 0.5f), new Vector2(380, 60)); ipHint.color = new Color(1, 1, 1, 0.45f);
        ipField.textComponent = ipText; ipField.placeholder = ipHint; ipField.text = PlayerPrefs.GetString("joinIp", "");
        netStatus = Txt(menu.transform, "", 32, FontStyle.Normal, new Vector2(0.36f, 0.21f), new Vector2(700, 70)); netStatus.color = new Color(0.6f, 0.85f, 1f);
        menuBest = Txt(menu.transform, "", 34, FontStyle.Normal, new Vector2(0.5f, 0.6f - 0.06f), new Vector2(1400, 60));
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
        nextBtn = Btn(resultPanel.transform, "NEXT PLACE", new Vector2(0.5f, 0.12f), new Vector2(420, 90), new Color(0.95f, 0.66f, 0.18f), Next, 38).gameObject;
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
