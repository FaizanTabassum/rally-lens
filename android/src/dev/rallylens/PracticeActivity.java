package dev.rallylens;

import android.Manifest;
import android.app.Activity;
import android.content.*;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Bundle;
import android.webkit.*;
import android.view.WindowManager;
import java.io.IOException;

public final class PracticeActivity extends Activity {
    private static final String HOST = "appassets.androidplatform.net";
    private WebView web;
    private PermissionRequest waiting;

    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        web = new WebView(this);
        web.setBackgroundColor(0xff091515);
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setDomStorageEnabled(true);
        web.getSettings().setAllowFileAccess(false);
        web.getSettings().setMediaPlaybackRequiresUserGesture(false);
        web.addJavascriptInterface(new ReplayWriter(this),"GalleryWriter");
        Intent sessions=new Intent().setClassName(this,"dev.rallylens.SessionsActivity");
        if(sessions.resolveActivityInfo(getPackageManager(),0)!=null){
            web.addJavascriptInterface(new Object(){
                @JavascriptInterface public void open(){
                    runOnUiThread(()->{if(!isFinishing()&&!isDestroyed())startActivity(sessions);});
                }
            },"WristSessions");
        }
        web.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest r) {
                return true;
            }
            @Override public WebResourceResponse shouldInterceptRequest(WebView v, WebResourceRequest r) {
                Uri url = r.getUrl();
                if (!HOST.equals(url.getHost()) || !"https".equals(url.getScheme()))
                    return "https".equals(url.getScheme()) &&
                        ("cdn.jsdelivr.net".equals(url.getHost()) || "storage.googleapis.com".equals(url.getHost()))
                        ? null : new WebResourceResponse("text/plain", "UTF-8", null);
                String path = url.getPath();
                String mime = path.endsWith(".html") ? "text/html" : "text/javascript";
                try {
                    if ("/weights.js".equals(path) || "/classify.js".equals(path) || "/replay.js".equals(path) || "/camera.html".equals(path) || "/personal.js".equals(path) || "/learned.js".equals(path) || "/practice.js".equals(path) || "/report.js".equals(path) || "/target.js".equals(path) || "/motion.js".equals(path))
                        return new WebResourceResponse(mime, "UTF-8", getAssets().open(path.substring(1)));
                } catch (IOException ignored) {}
                return new WebResourceResponse("text/plain", "UTF-8", null);
            }
        });
        web.setWebChromeClient(new WebChromeClient() {
            @Override public void onPermissionRequest(PermissionRequest request) {
                if (!HOST.equals(request.getOrigin().getHost()) ||
                    !java.util.Arrays.asList(request.getResources()).contains(PermissionRequest.RESOURCE_VIDEO_CAPTURE)) {
                    request.deny(); return;
                }
                if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED)
                    request.grant(new String[]{PermissionRequest.RESOURCE_VIDEO_CAPTURE});
                else {
                    waiting = request;
                    requestPermissions(new String[]{Manifest.permission.CAMERA}, 1);
                }
            }
            @Override public void onPermissionRequestCanceled(PermissionRequest request) {
                if (waiting == request) waiting = null;
            }
        });
        setContentView(web);
        web.loadUrl("https://" + HOST + "/camera.html");
    }
    @Override public void onRequestPermissionsResult(int code, String[] perms, int[] results) {
        super.onRequestPermissionsResult(code, perms, results);
        if (code == 1 && waiting != null) {
            if (results.length > 0 && results[0] == PackageManager.PERMISSION_GRANTED)
                waiting.grant(new String[]{PermissionRequest.RESOURCE_VIDEO_CAPTURE});
            else waiting.deny();
            waiting = null;
        }
    }
    void replayFinished(boolean saved){
        runOnUiThread(()->{
            if(!isDestroyed())web.evaluateJavascript("window.replayResult?.("+saved+")",null);
        });
    }
    @Override protected void onStop() {
        super.onStop();
        web.evaluateJavascript("window.stopPractice?.()", null);
    }
    @Override protected void onDestroy() {
        web.destroy();
        super.onDestroy();
    }
}
