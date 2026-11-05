using System.Collections;
using UnityEngine;

/// Prince-of-Persia style traversal: run, jump with real gravity arcs, auto-grab ledges, hang & shimmy,
/// climb up, vault low obstacles, wall-run along walls. Movement speed is fed to the animator 1:1 with the
/// clips' measured speeds, so feet match the ground (no sliding).
[RequireComponent(typeof(CharacterController), typeof(Animator))]
public class ParkourController : MonoBehaviour
{
    public Transform cameraRig;
    public float walkSpeed = 1.5f, runSpeed = 4.2f, jumpHeight = 1.25f, gravity = -22f, turnSpeed = 720f;
    public LayerMask climbable = ~0;

    public enum State { Ground, Air, Hang, Climbing, Vault, WallRun, Dead }
    public State state { get; private set; }

    CharacterController cc; Animator anim;
    Vector3 vel; Vector2 stick; bool runHeld, jumpPressed;
    Vector3 ledgePoint, ledgeNormal, wallNormal; float wallRunT, coyote, jumpBuffer;
    public Vector3 checkpoint;
    public System.Action<string> Toast;

    static readonly int Speed = Animator.StringToHash("Speed"), Grounded = Animator.StringToHash("Grounded"),
        VertVel = Animator.StringToHash("VertVel"), Hang = Animator.StringToHash("Hang"), ClimbUp = Animator.StringToHash("ClimbUp"),
        Vault = Animator.StringToHash("Vault"), WallRun = Animator.StringToHash("WallRun"), Dead = Animator.StringToHash("Dead"),
        Shimmy = Animator.StringToHash("Shimmy");

    void Awake() { cc = GetComponent<CharacterController>(); anim = GetComponent<Animator>(); anim.applyRootMotion = false; checkpoint = transform.position; }

    public string Debug => $"state={state} grounded={cc.isGrounded} vel={vel} stick={stick} pos={transform.position} ccEnabled={cc.enabled} enabled={enabled}";

    public void Input(Vector2 s, bool run, bool jump) { stick = s; runHeld = run; if (jump) jumpBuffer = 0.15f; }

    Vector3 CamRel(Vector2 s)
    {
        Vector3 f = cameraRig ? Vector3.ProjectOnPlane(cameraRig.forward, Vector3.up).normalized : Vector3.forward;
        return (f * s.y + Vector3.Cross(Vector3.up, f) * s.x);
    }

    void Update()
    {
        jumpBuffer -= Time.deltaTime;
        switch (state)
        {
            case State.Ground: case State.Air: Locomotion(); break;
            case State.Hang: Hanging(); break;
            case State.WallRun: WallRunning(); break;
        }
        anim.SetBool(Grounded, state == State.Ground);
        anim.SetFloat(VertVel, vel.y);
        anim.SetBool(Hang, state == State.Hang);
        anim.SetBool(WallRun, state == State.WallRun);
        if (transform.position.y < -15) Die("You fell.");
    }

    void Locomotion()
    {
        bool grounded = cc.isGrounded;
        coyote = grounded ? 0.12f : coyote - Time.deltaTime;
        Vector3 want = CamRel(stick);
        float target = Mathf.Clamp01(want.magnitude) * (runHeld || stick.magnitude > 0.9f ? runSpeed : walkSpeed);
        if (want.sqrMagnitude > 0.01f)
            transform.rotation = Quaternion.RotateTowards(transform.rotation, Quaternion.LookRotation(want), turnSpeed * Time.deltaTime * (grounded ? 1 : 0.35f));
        // only move along the facing direction -> no sideways skating while turning
        Vector3 h = new Vector3(vel.x, 0, vel.z);
        float facing = want.sqrMagnitude > 0.01f ? Mathf.Clamp01(Vector3.Dot(transform.forward, want.normalized)) : 0;
        Vector3 hTarget = transform.forward * target * facing;
        h = Vector3.MoveTowards(h, hTarget, (grounded ? 18f : 4f) * Time.deltaTime);

        if (grounded && vel.y < 0) vel.y = -2f;
        if (jumpBuffer > 0 && coyote > 0)
        {
            jumpBuffer = 0; coyote = 0;
            if (TryVault()) return;
            vel.y = Mathf.Sqrt(-2f * gravity * jumpHeight);
        }
        vel.y += gravity * Time.deltaTime;
        vel = new Vector3(h.x, vel.y, h.z);
        cc.Move(vel * Time.deltaTime);
        state = cc.isGrounded ? State.Ground : State.Air;
        anim.SetFloat(Speed, h.magnitude, 0.08f, Time.deltaTime);

        if (state == State.Air && vel.y < 2f && TryGrabLedge()) return;
        if (state == State.Air && h.magnitude > 2.5f && TryWallRun()) return;
    }

    // ---------------- ledges ----------------
    bool TryGrabLedge()
    {
        Vector3 chest = transform.position + Vector3.up * 1.5f;
        if (!Physics.SphereCast(chest - transform.forward * 0.1f, 0.15f, transform.forward, out var wall, 0.6f, climbable, QueryTriggerInteraction.Ignore)) return false;
        if (Vector3.Angle(wall.normal, Vector3.up) < 60) return false;
        Vector3 above = wall.point - wall.normal * 0.15f + Vector3.up * 0.7f;
        if (!Physics.Raycast(above, Vector3.down, out var top, 0.9f, climbable, QueryTriggerInteraction.Ignore)) return false;
        if (Vector3.Angle(top.normal, Vector3.up) > 30) return false;
        ledgePoint = new Vector3(wall.point.x, top.point.y, wall.point.z); ledgeNormal = Flat(wall.normal);
        state = State.Hang; vel = Vector3.zero;
        StartCoroutine(SnapTo(HangPos(), Quaternion.LookRotation(-ledgeNormal), 0.12f));
        return true;
    }
    Vector3 HangPos() => ledgePoint + ledgeNormal * 0.32f + Vector3.down * 1.95f;

    void Hanging()
    {
        Vector3 right = Vector3.Cross(Vector3.up, -ledgeNormal);
        float side = Vector3.Dot(CamRel(stick), right);
        anim.SetFloat(Shimmy, side, 0.1f, Time.deltaTime);
        if (Mathf.Abs(side) > 0.3f)
        {
            Vector3 step = right * Mathf.Sign(side) * 1.1f * Time.deltaTime;
            // keep a hand on the edge: probe ahead for a ledge top
            Vector3 probe = ledgePoint + step + right * Mathf.Sign(side) * 0.3f - ledgeNormal * 0.15f + Vector3.up * 0.3f;
            if (Physics.Raycast(probe, Vector3.down, out var top, 0.6f, climbable) && Mathf.Abs(top.point.y - ledgePoint.y) < 0.15f)
            { ledgePoint += step; cc.enabled = false; transform.position = HangPos(); cc.enabled = true; }
        }
        float up = Vector3.Dot(CamRel(stick), -ledgeNormal);
        if (jumpBuffer > 0 || up > 0.6f)
        {
            jumpBuffer = 0;
            Vector3 stand = ledgePoint - ledgeNormal * 0.45f;
            if (!Physics.CheckCapsule(stand + Vector3.up * 0.4f, stand + Vector3.up * 1.6f, 0.28f, climbable, QueryTriggerInteraction.Ignore))
                StartCoroutine(ClimbUpRoutine(stand));
        }
        else if (up < -0.6f) { state = State.Air; vel = ledgeNormal * 1.5f; }   // let go
    }

    IEnumerator ClimbUpRoutine(Vector3 stand)
    {
        state = State.Climbing; anim.SetTrigger(ClimbUp);
        Vector3 a = transform.position, mid = new Vector3(a.x, stand.y + 0.1f, a.z);
        yield return Path(a, mid, 0.45f);
        yield return Path(mid, stand, 0.35f);
        state = State.Ground;
    }

    // ---------------- vault ----------------
    bool TryVault()
    {
        Vector3 knee = transform.position + Vector3.up * 0.6f;
        if (!Physics.Raycast(knee, transform.forward, out var hit, 1.2f, climbable, QueryTriggerInteraction.Ignore)) return false;
        if (Physics.Raycast(transform.position + Vector3.up * 1.4f, transform.forward, hit.distance + 0.3f, climbable, QueryTriggerInteraction.Ignore)) return false; // too tall
        Vector3 over = hit.point + transform.forward * 1.4f;
        if (!Physics.Raycast(over + Vector3.up * 1.5f, Vector3.down, out var land, 3f, climbable)) return false;
        StartCoroutine(VaultRoutine(hit.point, land.point));
        return true;
    }
    IEnumerator VaultRoutine(Vector3 obstacle, Vector3 land)
    {
        state = State.Vault; anim.SetTrigger(Vault);
        Vector3 a = transform.position;
        float topY = obstacle.y + 0.55f;
        for (float t = 0; t < 1; t += Time.deltaTime / 0.55f)
        {
            Vector3 p = Vector3.Lerp(a, land, t); p.y = Mathf.Lerp(a.y, land.y, t) + Mathf.Sin(t * Mathf.PI) * (topY - a.y);
            Teleport(p); yield return null;
        }
        Teleport(land); vel = transform.forward * runSpeed * 0.8f; state = State.Ground;
    }

    // ---------------- wall run ----------------
    bool TryWallRun()
    {
        foreach (float s in new[] { 1f, -1f })
            if (Physics.Raycast(transform.position + Vector3.up, transform.right * s, out var hit, 0.7f, climbable, QueryTriggerInteraction.Ignore)
                && Mathf.Abs(hit.normal.y) < 0.2f && hit.collider.CompareTag("WallRun"))
            {
                wallNormal = hit.normal; wallRunT = 1.1f; state = State.WallRun;
                anim.SetFloat(Shimmy, s); vel.y = 1.5f; return true;
            }
        return false;
    }
    void WallRunning()
    {
        wallRunT -= Time.deltaTime;
        Vector3 along = Vector3.ProjectOnPlane(transform.forward, wallNormal).normalized;
        transform.rotation = Quaternion.LookRotation(along);
        vel = along * runSpeed + Vector3.up * (vel.y + gravity * 0.25f * Time.deltaTime);
        cc.Move((vel - wallNormal * 0.5f) * Time.deltaTime);
        bool onWall = Physics.Raycast(transform.position + Vector3.up, -wallNormal, 0.8f, climbable);
        if (jumpBuffer > 0) { jumpBuffer = 0; vel = wallNormal * 4.5f + along * 3f + Vector3.up * 7f; transform.rotation = Quaternion.LookRotation(Flat(vel)); state = State.Air; return; }
        if (wallRunT <= 0 || !onWall || cc.isGrounded) state = cc.isGrounded ? State.Ground : State.Air;
    }

    // ---------------- death / checkpoints ----------------
    public void Die(string why)
    {
        if (state == State.Dead) return;
        StartCoroutine(DieRoutine(why));
    }
    IEnumerator DieRoutine(string why)
    {
        state = State.Dead; anim.SetBool(Dead, true); Toast?.Invoke(why);
        yield return new WaitForSeconds(1.4f);
        anim.SetBool(Dead, false); vel = Vector3.zero; Teleport(checkpoint); state = State.Ground;
    }

    // ---------------- helpers ----------------
    static Vector3 Flat(Vector3 v) { v.y = 0; return v.normalized; }
    public void Teleport(Vector3 p) { cc.enabled = false; transform.position = p; cc.enabled = true; vel = Vector3.zero; }
    IEnumerator Path(Vector3 a, Vector3 b, float dur)
    { for (float t = 0; t < 1; t += Time.deltaTime / dur) { Teleport(Vector3.Lerp(a, b, Mathf.SmoothStep(0, 1, t))); yield return null; } Teleport(b); }
    IEnumerator SnapTo(Vector3 p, Quaternion r, float dur)
    {
        Vector3 a = transform.position; Quaternion ra = transform.rotation;
        for (float t = 0; t < 1; t += Time.deltaTime / dur) { Teleport(Vector3.Lerp(a, p, t)); transform.rotation = Quaternion.Slerp(ra, r, t); yield return null; }
        Teleport(p); transform.rotation = r;
    }

    // hands ON the ledge while hanging / climbing
    void OnAnimatorIK(int layer)
    {
        float w = state == State.Hang || state == State.Climbing ? 1 : 0;
        Vector3 right = Vector3.Cross(Vector3.up, -ledgeNormal);
        foreach (var (g, s) in new[] { (AvatarIKGoal.LeftHand, -1f), (AvatarIKGoal.RightHand, 1f) })
        {
            anim.SetIKPositionWeight(g, w);
            if (w > 0) anim.SetIKPosition(g, ledgePoint + right * s * 0.22f + ledgeNormal * 0.02f + Vector3.up * 0.03f);
        }
    }
}
