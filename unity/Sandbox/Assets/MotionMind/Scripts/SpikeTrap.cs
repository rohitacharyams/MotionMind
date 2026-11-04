using System.Collections;
using UnityEngine;

public class SpikeTrap : Hazard
{
    public float period = 2.4f, upTime = 0.9f, offset;
    public Transform spikes;
    bool up;
    void Update()
    {
        float t = Mathf.Repeat(Time.time + offset, period);
        up = t < upTime;
        float target = up ? 0f : -0.45f;
        var p = spikes.localPosition; p.y = Mathf.MoveTowards(p.y, target, (up ? 9f : 2f) * Time.deltaTime); spikes.localPosition = p;
    }
    void OnTriggerStay(Collider c) { if (up && spikes.localPosition.y > -0.15f) Hero(c)?.Die("Impaled by spikes. Watch the rhythm."); }
}

