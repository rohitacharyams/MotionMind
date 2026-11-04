using System.Collections;
using UnityEngine;
using UnityEngine.AI;

/// Moves the hero the way console games do: the ANIMATION decides how far she travels (root motion),
/// so feet never slide; the NavMesh only steers and keeps her out of walls.
/// Hands are placed with humanoid IK on the surface of whatever she holds or pushes.
[RequireComponent(typeof(Animator), typeof(NavMeshAgent))]
public class HeroMotor : MonoBehaviour
{
    public float walkSpeed = 1.4f, runSpeed = 3.6f, turnSpeed = 540f;
    public Transform cameraRig;

    Animator anim; NavMeshAgent agent;
    Vector3 wantDir; float wantSpeed;            // world-space intent this frame
    bool manual;                                  // joystick has control
    float ikWeight, ikTarget;
    Interactable held, pushing;
    Transform holdAnchor;
    public string Status { get; private set; } = "";

    static readonly int SpeedId = Animator.StringToHash("Speed"), CrouchId = Animator.StringToHash("Crouch"),
                        EmoteId = Animator.StringToHash("Emote");

    void Awake()
    {
        anim = GetComponent<Animator>(); agent = GetComponent<NavMeshAgent>();
        anim.applyRootMotion = true;
        agent.updatePosition = false; agent.updateRotation = false;
        agent.stoppingDistance = 0.15f; agent.autoBraking = true;
        holdAnchor = new GameObject("HoldAnchor").transform; holdAnchor.SetParent(transform, false);
    }

    // ---------------- manual control (joystick / WASD) ----------------
    public void Steer(Vector2 stick, bool run)
    {
        manual = stick.sqrMagnitude > 0.01f;
        if (!manual) return;
        if (grabbing || pushing) { Cancel(); }
        StopAllCoroutines(); agent.ResetPath(); Status = "";
        Vector3 f = cameraRig ? Vector3.ProjectOnPlane(cameraRig.forward, Vector3.up).normalized : Vector3.forward;
        Vector3 r = Vector3.Cross(Vector3.up, f);
        wantDir = (f * stick.y + r * stick.x).normalized;
        wantSpeed = Mathf.Clamp01(stick.magnitude) * (run ? runSpeed : walkSpeed) * (pushing ? 0.5f : 1f);
    }

    void Update()
    {
        if (!manual && agent.hasPath && !agent.pathPending)
        {
            Vector3 d = agent.steeringTarget - transform.position; d.y = 0;
            bool arrived = agent.remainingDistance <= agent.stoppingDistance;
            wantDir = arrived ? Vector3.zero : d.normalized;
            // slow down on the final metre so she plants her feet instead of overshooting
            wantSpeed = arrived ? 0 : Mathf.Min(wantSpeed > 0 ? wantSpeed : walkSpeed, walkSpeed * 0.5f + agent.remainingDistance);
        }
        else if (!manual) wantSpeed = 0;
        manual = false;   // must be re-asserted by Steer() every frame

        if (wantDir.sqrMagnitude > 0.01f && wantSpeed > 0.05f && !pushingLocked)
        {
            Quaternion to = Quaternion.LookRotation(wantDir);
            transform.rotation = Quaternion.RotateTowards(transform.rotation, to, turnSpeed * Time.deltaTime);
        }
        // do not walk forward while still facing away: avoids the moonwalk/side-slide
        float facing = wantDir.sqrMagnitude > 0.01f ? Mathf.Clamp01(Vector3.Dot(transform.forward, wantDir)) : 0;
        anim.SetFloat(SpeedId, wantSpeed * facing, 0.15f, Time.deltaTime);
        ikWeight = Mathf.MoveTowards(ikWeight, ikTarget, Time.deltaTime * 3f);
    }
    bool pushingLocked => pushing != null;   // while pushing she keeps facing the object

    void OnAnimatorMove()
    {
        Vector3 delta = anim.deltaPosition; delta.y = 0;
        if (pushing != null)
        {
            delta = Vector3.Project(delta, transform.forward);
            if (Vector3.Dot(delta, transform.forward) < 0) delta = Vector3.zero;
            if (pushing.Body && pushing.Body.SweepTest(delta.normalized, out _, delta.magnitude + 0.02f)) delta = Vector3.zero; // blocked: wall
            if (pushing.Body) pushing.Body.MovePosition(pushing.Body.position + delta);
        }
        agent.nextPosition = transform.position + delta;        // NavMesh clamps against walls/edges
        Vector3 p = agent.nextPosition;
        transform.position = p;
    }

    void OnAnimatorIK(int layer)
    {
        Interactable t = held ? held : pushing ? pushing : grabbing;
        if (t == null || ikWeight <= 0.001f)
        {
            anim.SetIKPositionWeight(AvatarIKGoal.LeftHand, 0); anim.SetIKPositionWeight(AvatarIKGoal.RightHand, 0);
            anim.SetIKRotationWeight(AvatarIKGoal.LeftHand, 0); anim.SetIKRotationWeight(AvatarIKGoal.RightHand, 0);
            return;
        }
        float chest = anim.GetBoneTransform(HumanBodyBones.Chest).position.y - 0.1f;
        t.HandPoints(transform.position, transform.forward, transform.right, chest,
                     out var l, out var r, out var nl, out var nr);
        // a few cm off the surface along its normal so the palm rests on it instead of sinking in
        Place(AvatarIKGoal.LeftHand, l + nl * 0.025f, nl, transform.right);
        Place(AvatarIKGoal.RightHand, r + nr * 0.025f, nr, -transform.right);
    }

    void Place(AvatarIKGoal g, Vector3 pos, Vector3 outward, Vector3 palmFacing)
    {
        anim.SetIKPositionWeight(g, ikWeight); anim.SetIKRotationWeight(g, ikWeight * 0.7f);
        anim.SetIKPosition(g, pos);
        // palm faces into the surface, fingers point forward/up
        anim.SetIKRotation(g, Quaternion.LookRotation(transform.forward, -outward));
    }

    // ---------------- commanded actions (each is a coroutine the brain runs in order) ----------------
    public IEnumerator MoveDir(string dir, float meters, bool run)
    {
        Vector3 f = cameraRig ? Vector3.ProjectOnPlane(cameraRig.forward, Vector3.up).normalized : transform.forward;
        if (dir == "forward" || dir == "back") f = transform.forward;   // "forward" = the way SHE faces, like in games
        Vector3 r = Vector3.Cross(Vector3.up, f);
        Vector3 v = dir == "back" ? -f : dir == "left" ? -r : dir == "right" ? r : f;
        yield return GoToPoint(transform.position + v * meters, run);
    }

    public IEnumerator GoToPoint(Vector3 p, bool run)
    {
        if (!NavMesh.SamplePosition(p, out var hit, 2f, NavMesh.AllAreas)) { Status = "I can't get there."; yield break; }
        agent.SetDestination(hit.position);
        wantSpeed = run ? runSpeed : walkSpeed;
        float t = 0;
        while (agent.pathPending || agent.remainingDistance > agent.stoppingDistance + 0.05f)
        {
            if ((t += Time.deltaTime) > 30f) break;
            yield return null;
        }
        agent.ResetPath(); wantSpeed = 0;
        yield return new WaitForSeconds(0.25f);   // let the walk blend out to idle
    }

    public IEnumerator GoTo(Interactable obj, bool run, float gap = 0.45f)
    {
        yield return GoToPoint(obj.Approach(transform.position, gap), run);
        yield return Face(obj.Col.bounds.center);
    }

    IEnumerator Face(Vector3 p)
    {
        Vector3 d = p - transform.position; d.y = 0;
        if (d.sqrMagnitude < 1e-4f) yield break;
        Quaternion to = Quaternion.LookRotation(d);
        while (Quaternion.Angle(transform.rotation, to) > 2f)
        {
            transform.rotation = Quaternion.RotateTowards(transform.rotation, to, turnSpeed * 0.5f * Time.deltaTime);
            yield return null;
        }
    }

    Interactable grabbing;
    public IEnumerator Grab(Interactable obj)
    {
        if (held) yield return Drop();
        if (obj.kind != InteractKind.Carry) { Status = $"The {obj.label} is too heavy to lift - try pushing it."; yield break; }
        yield return GoTo(obj, false, 0.3f);
        grabbing = obj;
        anim.SetBool(CrouchId, obj.Col.bounds.max.y < 0.9f);       // bend down for things on the floor
        yield return new WaitForSeconds(0.45f);
        ikTarget = 1; yield return new WaitForSeconds(0.35f);       // hands reach the sides
        if (obj.Body) obj.Body.isKinematic = true;
        foreach (var o in obj.GetComponents<NavMeshObstacle>()) o.enabled = false;
        obj.Col.isTrigger = true;                                   // don't shove her while carried
        Vector3 b = obj.Col.bounds.extents;
        float depth = Mathf.Abs(Vector3.Dot(b, transform.forward)) ;
        holdAnchor.localPosition = new Vector3(0, 1.0f, 0.2f + depth);
        held = obj; grabbing = null;
        anim.SetBool(CrouchId, false);
        Vector3 start = obj.transform.position; Vector3 off = obj.transform.position - obj.Col.bounds.center;
        for (float t = 0; t < 1; t += Time.deltaTime / 0.5f)            // lift with her, not teleport
        {
            obj.transform.position = Vector3.Lerp(start, holdAnchor.position + off, Mathf.SmoothStep(0, 1, t));
            yield return null;
        }
        obj.transform.SetParent(holdAnchor, true);
        obj.transform.position = holdAnchor.position + off;
    }

    public IEnumerator Drop()
    {
        if (!held) yield break;
        var obj = held;
        anim.SetBool(CrouchId, true); yield return new WaitForSeconds(0.45f);
        obj.transform.SetParent(null, true);
        Vector3 ground = obj.transform.position; ground.y -= obj.Col.bounds.min.y - transform.position.y;
        obj.transform.position = ground;
        obj.Col.isTrigger = false;
        if (obj.Body) obj.Body.isKinematic = false;
        foreach (var o in obj.GetComponents<NavMeshObstacle>()) o.enabled = true;
        held = null; ikTarget = 0;
        yield return new WaitForSeconds(0.2f);
        anim.SetBool(CrouchId, false);
    }

    public IEnumerator Push(Interactable obj, float meters = 3f)
    {
        if (held) yield return Drop();
        yield return GoTo(obj, false, 0.55f);
        foreach (var o in obj.GetComponents<NavMeshObstacle>()) o.enabled = false;
        if (obj.Body) obj.Body.isKinematic = true;
        pushing = obj; ikTarget = 1;
        yield return new WaitForSeconds(0.35f);
        Vector3 start = transform.position;
        wantDir = transform.forward; wantSpeed = walkSpeed * 0.5f;
        float t = 0;
        while (Vector3.Distance(start, transform.position) < meters && (t += Time.deltaTime) < 10f)
        {
            manual = true;   // keep Update from replacing this speed with NavMesh steering
            yield return null;
        }
        wantSpeed = 0; ikTarget = 0; pushing = null;
        if (obj.Body) obj.Body.isKinematic = false;
        foreach (var o in obj.GetComponents<NavMeshObstacle>()) o.enabled = true;
    }

    public IEnumerator Emote(AnimationClip clip, AnimatorOverrideController ov)
    {
        if (clip == null) { Status = "I don't know that move yet."; yield break; }
        ov["EMOTE_SLOT"] = clip;
        anim.SetTrigger(EmoteId);
        yield return new WaitForSeconds(clip.length);
    }

    public void Cancel()
    {
        StopAllCoroutines(); agent.ResetPath(); wantSpeed = 0;
        anim.SetBool(CrouchId, false);
        if (pushing) { if (pushing.Body) pushing.Body.isKinematic = false; foreach (var o in pushing.GetComponents<NavMeshObstacle>()) o.enabled = true; pushing = null; }
        grabbing = null; ikTarget = held ? 1 : 0;
    }
    public bool IsHolding => held != null;
}
