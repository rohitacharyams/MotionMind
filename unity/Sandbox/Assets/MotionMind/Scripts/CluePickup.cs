using UnityEngine;

public class CluePickup : MonoBehaviour
{
    public int index; public WorldGame game;
    void OnTriggerEnter(Collider c) { if (c.GetComponentInParent<ParkourController>()) game.Collected(index, gameObject); }
}
