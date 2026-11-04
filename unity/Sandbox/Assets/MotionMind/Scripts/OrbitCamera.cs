using UnityEngine;

/// Third-person follow camera: orbits the hero, never clips through walls, eases in behind her when idle.
public class OrbitCamera : MonoBehaviour
{
    public Transform target;
    public float distance = 3.6f, minDist = 1.4f, maxDist = 9f, height = 1.45f;
    public float yaw, pitch = 12f;
    public LayerMask blockers = ~0;
    float lastInput;

    public void Look(Vector2 d) { yaw += d.x; pitch = Mathf.Clamp(pitch - d.y, -25f, 70f); lastInput = Time.time; }
    public void Zoom(float d) { distance = Mathf.Clamp(distance + d, minDist, maxDist); }

    void LateUpdate()
    {
        if (!target) return;
        // after 2.5 s without touching the camera, drift back behind her like console games do
        if (Time.time - lastInput > 2.5f)
            yaw = Mathf.MoveTowardsAngle(yaw, target.eulerAngles.y, 60f * Time.deltaTime);
        Vector3 focus = target.position + Vector3.up * height;
        Quaternion rot = Quaternion.Euler(pitch, yaw, 0);
        Vector3 want = focus - rot * Vector3.forward * distance;
        float d = distance;
        if (Physics.SphereCast(focus, 0.2f, want - focus, out var hit, distance, blockers, QueryTriggerInteraction.Ignore)
            && !hit.transform.IsChildOf(target))
            d = Mathf.Max(hit.distance - 0.1f, 0.4f);
        transform.SetPositionAndRotation(focus - rot * Vector3.forward * d, rot);
    }
}
