using UnityEditor;

/// Tree billboards: keep alpha crisp (no mip blur turning leaves into mush) and clamp so edges don't wrap.
public class TreeTextureImport : AssetPostprocessor
{
    void OnPreprocessTexture()
    {
        if (!assetPath.Contains("/Resources/Trees/")) return;
        var t = (TextureImporter)assetImporter;
        t.alphaIsTransparency = true; t.mipmapEnabled = true; t.mipMapsPreserveCoverage = true; t.alphaTestReferenceValue = 0.45f;
        t.wrapMode = UnityEngine.TextureWrapMode.Clamp; t.maxTextureSize = 1024;
    }
}
