package dev.rallylens;

import android.Manifest;
import android.app.Activity;
import android.content.*;
import android.content.pm.PackageManager;
import android.content.pm.ActivityInfo;
import android.net.Uri;
import android.os.Bundle;
import android.webkit.*;
import android.view.WindowManager;
import java.io.IOException;

public final class PracticeActivity extends Activity {
    private static final String HOST = "appassets.androidplatform.net";
    private WebView web;
    private PermissionRequest waiting;
    private static final int PICK_VIDEO = 2;
    private static final int SAVE_REQUEST = 3;
    private ValueCallback<Uri[]> pendingVideo;
    private boolean pickingResults;
    private String pendingRequest;

    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        web = new WebView(this);
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setDomStorageEnabled(true);
        web.getSettings().setAllowFileAccess(false);
        web.getSettings().setMediaPlaybackRequiresUserGesture(false);
        web.addJavascriptInterface(new ReplayWriter(this),"GalleryWriter");
        web.addJavascriptInterface(new Object(){
            @JavascriptInterface public void save(String request){
                if(request==null||request.length()>2_000_000)return;
                runOnUiThread(()->{
                    if(isFinishing()||isDestroyed()||pendingRequest!=null||
                        !("https://"+HOST+"/camera.html").equals(web.getUrl()))return;
                    pendingRequest=request;
                    try {
                        startActivityForResult(new Intent(Intent.ACTION_CREATE_DOCUMENT)
                            .addCategory(Intent.CATEGORY_OPENABLE).setType("application/json")
                            .putExtra(Intent.EXTRA_TITLE,"RallyLens-"+System.currentTimeMillis()+".json"),SAVE_REQUEST);
                    } catch(ActivityNotFoundException|SecurityException ex) {
                        pendingRequest=null;
                        reviewMessage("Cannot open the file picker");
                    }
                });
            }
        },"VideoReview");
        web.addJavascriptInterface(new Object(){
            @JavascriptInterface public void cameraMode(boolean live){
                runOnUiThread(()->{
                    if(!isFinishing()&&!isDestroyed())setRequestedOrientation(live
                        ? ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE
                        : ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED);
                });
            }
        },"DisplayMode");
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
                String mime = path.endsWith(".html") ? "text/html" :
                    path.endsWith(".css") ? "text/css" : "text/javascript";
                try {
                    if ("/court.css".equals(path) || "/weights.js".equals(path) || "/classify.js".equals(path) || "/replay.js".equals(path) || "/camera.html".equals(path) || "/personal.js".equals(path) || "/learned.js".equals(path) || "/practice.js".equals(path) || "/report.js".equals(path) || "/target.js".equals(path) || "/motion.js".equals(path) || "/recovery.js".equals(path))
                        return new WebResourceResponse(mime, "UTF-8", getAssets().open(path.substring(1)));
                } catch (IOException ignored) {}
                return new WebResourceResponse("text/plain", "UTF-8", null);
            }
        });
        web.setWebChromeClient(new WebChromeClient() {
            @Override public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback,
                                                       FileChooserParams params) {
                if (pendingVideo != null || !("https://" + HOST + "/camera.html").equals(view.getUrl())
                        || params.getMode() != FileChooserParams.MODE_OPEN) return false;
                pendingVideo = callback;
                pickingResults = java.util.Arrays.asList(params.getAcceptTypes()).contains("application/json");
                try {
                    startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT)
                        .addCategory(Intent.CATEGORY_OPENABLE).setType(pickingResults ? "application/json" : "video/*")
                        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), PICK_VIDEO);
                } catch (ActivityNotFoundException | SecurityException ex) {
                    finishPicker(null);
                    android.widget.Toast.makeText(PracticeActivity.this, "Cannot open the file picker",
                        android.widget.Toast.LENGTH_SHORT).show();
                }
                return true;
            }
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
    private void reviewMessage(String text) {
        runOnUiThread(()->{
            if(!isFinishing()&&!isDestroyed())
                android.widget.Toast.makeText(this,text,android.widget.Toast.LENGTH_SHORT).show();
        });
    }
    private void finishPicker(Uri uri) {
        ValueCallback<Uri[]> callback = pendingVideo;
        pendingVideo = null;
        pickingResults = false;
        if (callback != null) callback.onReceiveValue(uri == null ? null : new Uri[]{uri});
    }
    @Override protected void onActivityResult(int code, int result, Intent data) {
        super.onActivityResult(code, result, data);
        if (code == SAVE_REQUEST) {
            String request=pendingRequest;
            pendingRequest=null;
            if(request==null||result!=RESULT_OK||data==null)return;
            Uri dest=data.getData();
            if(dest==null||!ContentResolver.SCHEME_CONTENT.equals(dest.getScheme()))return;
            new Thread(()->{
                try(java.io.OutputStream out=getContentResolver().openOutputStream(dest,"wt")){
                    if(out==null)throw new IOException();
                    out.write(request.getBytes(java.nio.charset.StandardCharsets.UTF_8));
                }catch(IOException|RuntimeException ex){
                    reviewMessage("Could not save the review request");
                    return;
                }
                reviewMessage("Review request saved");
            },"save-video-request").start();
            return;
        }
        if (code != PICK_VIDEO || pendingVideo == null) return;
        Uri uri = result == RESULT_OK && data != null ? data.getData() : null;
        if (uri == null || !ContentResolver.SCHEME_CONTENT.equals(uri.getScheme())) {
            finishPicker(null);
            return;
        }
        try {
            String type = getContentResolver().getType(uri);
            if (type != null && (pickingResults ? "application/json".equals(type) : type.startsWith("video/"))) {
                finishPicker(uri);
                return;
            }
        } catch (SecurityException | IllegalArgumentException ignored) {}
        finishPicker(null);
        android.widget.Toast.makeText(this, "Choose a readable file of the requested type", android.widget.Toast.LENGTH_SHORT).show();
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
    @Override public void onBackPressed() {
        web.evaluateJavascript("window.rallyBack?.()",handled->{
            if(!"true".equals(handled)&&!isDestroyed()&&!isFinishing())super.onBackPressed();
        });
    }
    @Override protected void onStop() {
        super.onStop();
        web.evaluateJavascript("window.practiceBackground?.()", null);
    }
    @Override protected void onDestroy() {
        finishPicker(null);
        web.destroy();
        super.onDestroy();
    }
}
