using System.Collections;
using UnityEngine;

public class Checkpoint : Hazard
{
    public Light flame; bool lit;
    void OnTriggerEnter(Collider c)
    {
        var h = Hero(c); if (!h || lit) return;
        lit = true; h.checkpoint = transform.position + Vector3.up * 0.1f; if (flame) flame.enabled = true;
        h.Toast?.Invoke("Checkpoint");
    }
}

