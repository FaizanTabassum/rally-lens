package dev.rallylens;

import android.app.*;
import android.content.*;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.os.*;
import android.view.*;
import android.widget.*;
import com.google.android.gms.wearable.*;
import java.io.*;

public class WatchActivity extends Activity {
    private static final int LIME=0xffd5fb72,DARK=0xff081615,SOFT=0xffb2c8c0;
    private final Handler ui=new Handler(Looper.getMainLooper());
    private LinearLayout box;
    private boolean showing,history,left;
    private TextView timer,total,note;
    private int unit;
    private final Runnable tick=new Runnable(){
        public void run(){
            if(!history&&showing!=Recorder.active)home();
            if(showing&&!history){
                timer.setText(SessionFile.time(SystemClock.elapsedRealtime()-Recorder.started));
                total.setText(String.valueOf(Recorder.swings));
                note.setText(Recorder.rows==0?"Starting…":"Swing estimates");
            }
            ui.postDelayed(this,400);
        }
    };
    @Override public void onCreate(Bundle b){
        super.onCreate(b);
        getWindow().setStatusBarColor(DARK);
        unit=Math.min(getResources().getDisplayMetrics().widthPixels,getResources().getDisplayMetrics().heightPixels);
        left=getPreferences(0).getBoolean("left",false);
        home();
    }
    @Override protected void onResume(){super.onResume();ui.post(tick);}
    @Override protected void onPause(){ui.removeCallbacks(tick);super.onPause();}
    @Override public void onBackPressed(){if(history)home();else super.onBackPressed();}
    private void layout(){
        ScrollView scroll=new ScrollView(this);
        scroll.setBackgroundColor(DARK);scroll.setFillViewport(true);
        box=new LinearLayout(this);box.setOrientation(LinearLayout.VERTICAL);
        box.setGravity(Gravity.CENTER);
        box.setPadding(unit/8,unit/10,unit/8,unit/10);
        scroll.addView(box);setContentView(scroll);
    }
    private TextView label(String s,int color,float size){
        TextView v=new TextView(this);
        v.setGravity(Gravity.CENTER);v.setTextColor(color);v.setText(s);
        v.setTextSize(android.util.TypedValue.COMPLEX_UNIT_PX,unit*size);
        v.setIncludeFontPadding(false);v.setPadding(0,unit/120,0,unit/120);
        box.addView(v);return v;
    }
    private void button(String s,boolean primary,View.OnClickListener click){
        TextView v=label(s,primary?DARK:Color.WHITE,.073f);
        v.setTypeface(Typeface.DEFAULT_BOLD);
        v.setMinHeight(unit/5);
        GradientDrawable bg=new GradientDrawable();bg.setCornerRadius(unit/6);
        bg.setColor(primary?LIME:0xff203831);v.setBackground(bg);
        LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(unit*68/100,-2);
        p.topMargin=unit/55;v.setLayoutParams(p);v.setOnClickListener(click);
    }
    private void home(){
        history=false;showing=Recorder.active;layout();
        if(showing){
            timer=label("00:00",LIME,.106f);
            total=label("0",Color.WHITE,.21f);
            note=label("Starting…",SOFT,.062f);
            button("End match",true,v->{
                v.setEnabled(false);((TextView)v).setText("Saving…");
                stopService(new Intent(this,Recorder.class));
            });
            return;
        }
        label("RALLY LENS",LIME,.069f).setTypeface(Typeface.DEFAULT_BOLD);
        if(!Recorder.status.isEmpty())label(Recorder.status,Color.WHITE,.065f);
        button(left?"Left wrist":"Right wrist",false,v->{
            left=!left;getPreferences(0).edit().putBoolean("left",left).apply();home();
        });
        button("Start match",true,v->{
            v.setEnabled(false);
            try{startForegroundService(new Intent(this,Recorder.class).putExtra("left",left));}
            catch(RuntimeException e){Recorder.status="Unable to start";home();}
            ui.postDelayed(()->{if(!Recorder.active&&!history)home();},1200);
        });
        if(SessionFile.list(getFilesDir()).length>0)button("Sessions",false,v->sessions());
    }
    private void sessions(){
        history=true;layout();
        button("Back",false,v->home());
        for(File file:SessionFile.list(getFilesDir())){
            label(SessionFile.date(file),LIME,.071f);
            button("Send to phone",true,v->send(file,(TextView)v));
            button("Delete local",false,v->new AlertDialog.Builder(this).setMessage("Delete watch copy?")
                .setNegativeButton("Cancel",null).setPositiveButton("Delete",(dialog,id)->{
                    if(!file.delete())toast("Could not delete");sessions();
                }).show());
        }
    }
    private void toast(String s){Toast.makeText(this,s,Toast.LENGTH_LONG).show();}
    private void send(File file,TextView v){
        v.setEnabled(false);v.setText("Sending…");
        try{
            ParcelFileDescriptor fd=ParcelFileDescriptor.open(file,ParcelFileDescriptor.MODE_READ_ONLY);
            PutDataMapRequest req=PutDataMapRequest.create(SessionFile.PATH+file.getName());
            req.getDataMap().putAsset("samples",Asset.createFromFd(fd));
            req.getDataMap().putLong("bytes",file.length());
            req.getDataMap().putLong("attempt",System.currentTimeMillis());
            Wearable.getDataClient(this).putDataItem(req.asPutDataRequest().setUrgent()).addOnCompleteListener(t->{
                try{fd.close();}catch(IOException ignored){}
                v.setEnabled(true);v.setText(t.isSuccessful()?"Queued · retry":"Retry");
                toast(t.isSuccessful()?"Queued. Check Watch on phone.":"Send failed. Retry when connected.");
            });
        }catch(Exception e){v.setText("Retry");v.setEnabled(true);}
    }
}
