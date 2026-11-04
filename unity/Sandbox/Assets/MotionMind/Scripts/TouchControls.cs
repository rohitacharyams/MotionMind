using UnityEngine;
using UnityEngine.EventSystems;

/// Phone controls like mobile GTA/PUBG: left thumb = floating joystick that moves the hero,
/// right thumb drag = look around, pinch = zoom. On PC: WASD + Shift, right-mouse drag, scroll wheel.
public class TouchControls : MonoBehaviour
{
    public HeroMotor hero;
    public OrbitCamera cam;
    public RectTransform stickBase, stickKnob;   // visuals (optional)
    public float stickRadius = 90f;

    int stickFinger = -1, lookFinger = -1;
    Vector2 stickOrigin, stick;
    float lastPinch;

    void Update()
    {
        stick = Vector2.zero;
        bool run = false;
#if UNITY_EDITOR || UNITY_STANDALONE
        stick = new Vector2(Input.GetAxisRaw("Horizontal"), Input.GetAxisRaw("Vertical"));
        run = Input.GetKey(KeyCode.LeftShift);
        if (Input.GetMouseButton(1)) cam.Look(new Vector2(Input.GetAxis("Mouse X"), Input.GetAxis("Mouse Y")) * 6f);
        cam.Zoom(-Input.mouseScrollDelta.y * 0.6f);
#endif
        for (int i = 0; i < Input.touchCount; i++)
        {
            Touch t = Input.GetTouch(i);
            if (t.phase == TouchPhase.Began)
            {
                if (EventSystem.current && EventSystem.current.IsPointerOverGameObject(t.fingerId)) continue;
                if (t.position.x < Screen.width * 0.45f && stickFinger < 0) { stickFinger = t.fingerId; stickOrigin = t.position; }
                else if (lookFinger < 0) lookFinger = t.fingerId;
            }
            if (t.fingerId == stickFinger)
            {
                Vector2 d = Vector2.ClampMagnitude(t.position - stickOrigin, stickRadius);
                stick = d / stickRadius;
                run = d.magnitude >= stickRadius * 0.95f;            // push to the edge to run
                if (t.phase is TouchPhase.Ended or TouchPhase.Canceled) { stickFinger = -1; stick = Vector2.zero; }
            }
            else if (t.fingerId == lookFinger)
            {
                cam.Look(t.deltaPosition * 0.25f);
                if (t.phase is TouchPhase.Ended or TouchPhase.Canceled) lookFinger = -1;
            }
        }
        if (Input.touchCount == 2 && stickFinger < 0)
        {
            float d = Vector2.Distance(Input.GetTouch(0).position, Input.GetTouch(1).position);
            if (Input.GetTouch(1).phase != TouchPhase.Began) cam.Zoom((lastPinch - d) * 0.01f);
            lastPinch = d;
        }
        hero.Steer(stick, run);

        if (stickBase)
        {
            bool on = stickFinger >= 0;
            stickBase.gameObject.SetActive(on);
            if (on) { stickBase.position = stickOrigin; stickKnob.position = stickOrigin + stick * stickRadius; }
        }
    }
}
