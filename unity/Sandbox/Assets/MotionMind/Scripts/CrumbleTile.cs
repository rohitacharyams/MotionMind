using System.Collections;
using UnityEngine;

public class CrumbleTile : Hazard
{
    public float delay = 0.6f; bool going; Vector3 home;
    void Start() => home = transform.position;
    void OnTriggerEnter(Collider c) { if (!going && Hero(c)) StartCoroutine(Fall()); }
    IEnumerator Fall()
    {
        going = true;
        for (float t = 0; t < delay; t += Time.deltaTime) { transform.position = home + Random.insideUnitSphere * 0.03f; yield return null; }
        var rb = gameObject.AddComponent<Rigidbody>(); rb.mass = 50;
        yield return new WaitForSeconds(4f);
        Destroy(rb); transform.SetPositionAndRotation(home, Quaternion.identity); going = false;   // respawn for retries
    }
}

