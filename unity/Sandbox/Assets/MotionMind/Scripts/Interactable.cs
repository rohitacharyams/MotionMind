using UnityEngine;

public enum InteractKind { Carry, Push, Climb, Use }

/// Anything the hero can be told to interact with. Hand positions are computed from the collider surface,
/// so hands always rest ON the object (never inside it), whatever its size.
[RequireComponent(typeof(Collider))]
public class Interactable : MonoBehaviour
{
    public string label = "crate";
    public InteractKind kind = InteractKind.Carry;
    [Tooltip("Climb only: top point the hero ends at.")] public Transform top;

    public Collider Col { get; private set; }
    public Rigidbody Body { get; private set; }

    void Awake() { Col = GetComponent<Collider>(); Body = GetComponent<Rigidbody>(); }

    /// Surface points for the left and right hand when an actor at `from`, facing `fwd`, holds this object.
    /// Carry: hands on the object's left/right sides at mid-height. Push: palms on the near face at chest height.
    public void HandPoints(Vector3 from, Vector3 fwd, Vector3 right, float chestY,
                           out Vector3 left, out Vector3 rightHand, out Vector3 normalL, out Vector3 normalR)
    {
        Bounds b = Col.bounds;
        if (kind == InteractKind.Carry)
        {
            float big = b.extents.magnitude + 1f;
            Vector3 c = b.center;
            left = Col.ClosestPoint(c - right * big);
            rightHand = Col.ClosestPoint(c + right * big);
            normalL = -right; normalR = right;
        }
        else
        {
            float y = Mathf.Clamp(chestY, b.min.y + 0.05f, b.max.y - 0.05f);
            Vector3 probe = new Vector3(from.x, y, from.z);
            left = Col.ClosestPoint(probe - right * 0.22f);
            rightHand = Col.ClosestPoint(probe + right * 0.22f);
            normalL = normalR = -fwd;
        }
    }

    /// Point on the ground in front of the object's nearest face, where the actor should stand.
    public Vector3 Approach(Vector3 from, float gap)
    {
        Vector3 p = Col.ClosestPoint(from);
        Vector3 away = from - p; away.y = 0;
        if (away.sqrMagnitude < 1e-4f) { away = from - Col.bounds.center; away.y = 0; }
        return p + away.normalized * gap;
    }
}
