package com.cinemood.app;

import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.webkit.JavascriptInterface;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;

/**
 * CineMood Android shell: a WebView that opens the CineMood server running on your PC
 * (same Wi-Fi) or anywhere you host it. First launch shows a setup screen for the server address.
 */
public class MainActivity extends Activity {
    private static final int FILE_REQ = 42;
    private WebView web;
    private FrameLayout root;
    private View customView;
    private WebChromeClient.CustomViewCallback customCallback;
    private ValueCallback<Uri[]> fileCallback;
    private SharedPreferences prefs;
    private String serverHost = "";
    private WebChromeClient chrome;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        prefs = getSharedPreferences("cinemood", Context.MODE_PRIVATE);
        root = new FrameLayout(this);
        root.setBackgroundColor(Color.parseColor("#0a0a0f"));
        web = new WebView(this);
        web.setBackgroundColor(Color.parseColor("#0a0a0f"));
        root.addView(web, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        setContentView(root);

        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setDatabaseEnabled(true);
        s.setMediaPlaybackRequiresUserGesture(false);
        s.setLoadWithOverviewMode(true);
        s.setUseWideViewPort(true);
        s.setAllowFileAccess(true);
        s.setMixedContentMode(WebSettings.MIXED_CONTENT_ALWAYS_ALLOW);
        s.setUserAgentString(s.getUserAgentString() + " CineMoodApp/1.0");
        web.addJavascriptInterface(new Bridge(), "CineMoodApp");

        web.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, String url) {
                Uri u = Uri.parse(url);
                String scheme = u.getScheme() == null ? "" : u.getScheme();
                if (scheme.equals("file")) return false;
                if ((scheme.equals("http") || scheme.equals("https")) && serverHost.equals(u.getHost())) return false;
                try { startActivity(new Intent(Intent.ACTION_VIEW, u)); } catch (Exception ignored) { }
                return true; // Letterboxd, IMDb, JustWatch, YouTube… open in the browser / their apps
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest req, WebResourceError err) {
                if (req.isForMainFrame()) showSetup(true);
            }

            @SuppressWarnings("deprecation")
            @Override
            public void onReceivedError(WebView view, int code, String desc, String failingUrl) {
                if (failingUrl != null && failingUrl.equals(view.getUrl())) showSetup(true);
            }

            @Override
            public void onPageStarted(WebView view, String url, Bitmap favicon) { super.onPageStarted(view, url, favicon); }
        });

        chrome = new WebChromeClient() {
            @Override
            public void onShowCustomView(View view, CustomViewCallback callback) {   // fullscreen trailers
                if (customView != null) { callback.onCustomViewHidden(); return; }
                customView = view;
                customCallback = callback;
                root.addView(view, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
                web.setVisibility(View.GONE);
                getWindow().addFlags(WindowManager.LayoutParams.FLAG_FULLSCREEN);
            }

            @Override
            public void onHideCustomView() {
                if (customView == null) return;
                root.removeView(customView);
                customView = null;
                web.setVisibility(View.VISIBLE);
                getWindow().clearFlags(WindowManager.LayoutParams.FLAG_FULLSCREEN);
                if (customCallback != null) customCallback.onCustomViewHidden();
            }

            @Override
            public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback, FileChooserParams params) {
                // Letterboxd export ZIP / CSV upload
                if (fileCallback != null) fileCallback.onReceiveValue(null);
                fileCallback = callback;
                Intent i = new Intent(Intent.ACTION_GET_CONTENT);
                i.addCategory(Intent.CATEGORY_OPENABLE);
                i.setType("*/*");
                try { startActivityForResult(Intent.createChooser(i, "Letterboxd export"), FILE_REQ); }
                catch (Exception e) { fileCallback = null; return false; }
                return true;
            }
        };
        web.setWebChromeClient(chrome);

        String server = prefs.getString("server", "");
        if (server.isEmpty()) showSetup(false); else openServer(server);
    }

    private void openServer(String url) {
        serverHost = Uri.parse(url).getHost();
        web.loadUrl(url);
    }

    private void showSetup(final boolean failed) {
        runOnUiThread(new Runnable() {
            public void run() {
                serverHost = "";
                web.loadUrl("file:///android_asset/setup.html" + (failed ? "?error=1" : ""));
            }
        });
    }

    @Override
    protected void onActivityResult(int req, int res, Intent data) {
        if (req == FILE_REQ && fileCallback != null) {
            Uri[] result = (res == RESULT_OK && data != null && data.getData() != null) ? new Uri[]{data.getData()} : null;
            fileCallback.onReceiveValue(result);
            fileCallback = null;
            return;
        }
        super.onActivityResult(req, res, data);
    }

    @Override
    public void onBackPressed() {
        if (customView != null) { chrome.onHideCustomView(); return; }
        if (web.canGoBack()) web.goBack(); else super.onBackPressed();
    }

    /** Exposed to JavaScript as window.CineMoodApp */
    public class Bridge {
        @JavascriptInterface
        public String getServer() { return prefs.getString("server", ""); }

        @JavascriptInterface
        public void saveServer(String url) {
            url = url.trim();
            if (!url.startsWith("http://") && !url.startsWith("https://")) {
                // bare IP / host:port on the home network -> http, a domain (e.g. xyz.hf.space) -> https
                boolean local = url.matches("^[0-9.]+(:\\d+)?(/.*)?$") || url.matches("^[^/]+:\\d+(/.*)?$") || url.startsWith("localhost");
                url = (local ? "http://" : "https://") + url;
            }
            if (url.endsWith("/")) url = url.substring(0, url.length() - 1);
            prefs.edit().putString("server", url).apply();
            final String u = url;
            runOnUiThread(new Runnable() { public void run() { openServer(u); } });
        }

        @JavascriptInterface
        public void openSettings() { showSetup(false); }
    }
}
