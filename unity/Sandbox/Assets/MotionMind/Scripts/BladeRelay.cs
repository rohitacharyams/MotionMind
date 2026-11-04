using UnityEngine;

/// Lets the moving blade's own trigger kill the hero (SwingBlade sits on the pivot, which has no collider).
public class BladeRelay : MonoBehaviour
{
    void OnTriggerEnter(Collider c) { var h = c.GetComponentInParent<ParkourController>(); if (h) h.Die("Sliced by the blade."); }
}
