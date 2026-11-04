using System.Collections;
using UnityEngine;

public class SwingBlade : Hazard
{
    public float angle = 70f, speed = 1.6f, offset;
    void Update() { transform.localRotation = Quaternion.Euler(0, 0, Mathf.Sin((Time.time + offset) * speed) * angle); }
    void OnTriggerEnter(Collider c) => Hero(c)?.Die("Sliced by the blade.");
}

