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
    private static final int MINT=0xff54efbd,DARK=Color.BLACK,SOFT=0xffbec4d1,BLUE=0xff73a5ff,STOP=0xffff796e;
    private final Handler ui=new Handler(Looper.getMainLooper());
    private LinearLayout box;
    private boolean showing,history,left,confirming;
    private TextView timer,total,note;
    private int unit;
    private Dial dial;

    private final class Dial extends View {
        private final Paint pen=new Paint(Paint.ANTI_ALIAS_FLAG);
        private final RectF rim=new RectF();
        Dial(){super(WatchActivity.this);
            pen.setStyle(Paint.Style.STROKE);pen.setStrokeCap(Paint.Cap.ROUND);
            pen.setStrokeWidth(unit*.021f);
        }
        @Override protected void onDraw(Canvas c){
            float pad=unit*.033f;
            rim.set(pad,pad,unit-pad,unit-pad);
            rim.offset((getWidth()-unit)/2f,(getHeight()-unit)/2f);
            if(showing){
                pen.setColor(0xff20282a);c.drawOval(rim,pen);
                long ms=SystemClock.elapsedRealtime()-Recorder.started;
                pen.setColor(MINT);c.drawArc(rim,-90,(ms%60000)*.006f,false,pen);
            }else{
                pen.setColor(BLUE);c.drawArc(rim,141,39,false,pen);
                pen.setColor(MINT);c.drawArc(rim,186,45,false,pen);
                pen.setColor(BLUE);c.drawArc(rim,-51,45,false,pen);
                pen.setColor(MINT);c.drawArc(rim,0,39,false,pen);
            }
        }
    }
    private final Runnable tick=new Runnable(){
        public void run(){
            if(!history&&showing!=Recorder.active)home();
            if(showing&&!history){
                dial.invalidate();
                timer.setText(SessionFile.time(SystemClock.elapsedRealtime()-Recorder.started));
                if(!confirming){
                    total.setText(String.valueOf(Recorder.swings));
                    note.setText(Recorder.rows==0?"Starting…":"Swings · estimated");
                }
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
    @Override public void onBackPressed(){if(history||confirming)home();else super.onBackPressed();}
    private void layout(){
        ScrollView scroll=new ScrollView(this);
        scroll.setFillViewport(true);
        FrameLayout face=new FrameLayout(this);face.setBackgroundColor(DARK);
        if(!history){dial=new Dial();face.addView(dial);}
        box=new LinearLayout(this);box.setOrientation(LinearLayout.VERTICAL);
        box.setGravity(Gravity.CENTER);
        int edge=history?unit/5:unit/10;
        box.setPadding(unit/8,edge,unit/8,edge);
        scroll.addView(box);face.addView(scroll);setContentView(face);
    }
    private TextView label(String s,int color,float size){
        TextView v=new TextView(this);
        v.setGravity(Gravity.CENTER);v.setTextColor(color);v.setText(s);
        v.setTextSize(android.util.TypedValue.COMPLEX_UNIT_PX,unit*size);
        v.setIncludeFontPadding(false);v.setPadding(0,unit/120,0,unit/120);
        box.addView(v);return v;
    }
    private void button(String s,int tint,View.OnClickListener click){
        Button v=new Button(this);
        v.setAllCaps(false);v.setText(s);v.setTextColor(tint!=0?DARK:Color.WHITE);
        v.setTextSize(android.util.TypedValue.COMPLEX_UNIT_PX,unit*.073f);
        v.setPadding(unit/40,0,unit/40,0);
        v.setStateListAnimator(null);
        box.addView(v);
        v.setTypeface(Typeface.DEFAULT_BOLD);
        v.setMinHeight(Math.max(unit/5,Math.round(40*getResources().getDisplayMetrics().density)));
        GradientDrawable bg=new GradientDrawable();bg.setCornerRadius(unit/6);
        bg.setColor(tint==0?0xff24262b:tint);
        v.setBackground(new android.graphics.drawable.RippleDrawable(
            android.content.res.ColorStateList.valueOf(0x44ffffff),bg,null));
        LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(unit*65/100,-2);
        p.topMargin=unit/55;v.setLayoutParams(p);v.setOnClickListener(click);
    }
    private void home(){
        history=false;confirming=false;showing=Recorder.active;layout();
        if(showing){
            timer=label(SessionFile.time(SystemClock.elapsedRealtime()-Recorder.started),MINT,.126f);
            timer.setTypeface(Typeface.create("sans-serif-medium",Typeface.NORMAL));
            total=label(String.valueOf(Recorder.swings),Color.WHITE,.224f);
            total.setTypeface(Typeface.DEFAULT_BOLD);
            note=label("Starting…",SOFT,.062f);
            button("End match",STOP,v->confirmEnd());
            return;
        }
        label("Rally Lens",MINT,.085f).setTypeface(Typeface.DEFAULT_BOLD);
        if(!Recorder.status.isEmpty())label(Recorder.status,Color.WHITE,.065f);
        button(left?"Left wrist":"Right wrist",0,v->{
            left=!left;getPreferences(0).edit().putBoolean("left",left).apply();home();
        });
        button("Start match",MINT,v->{
            v.setEnabled(false);((TextView)v).setText("Starting…");
            try{startForegroundService(new Intent(this,Recorder.class).putExtra("left",left));}
            catch(RuntimeException e){Recorder.status="Unable to start";home();}
            ui.postDelayed(()->{if(!Recorder.active&&!history)home();},1200);
        });
        if(SessionFile.list(getFilesDir()).length>0)button("Sessions",0,v->sessions());
    }
    private void confirmEnd(){
        confirming=true;layout();
        timer=label(SessionFile.time(SystemClock.elapsedRealtime()-Recorder.started),MINT,.105f);
        label("End match?",Color.WHITE,.083f).setTypeface(Typeface.DEFAULT_BOLD);
        button("End and save",STOP,v->{
            for(int i=0;i<box.getChildCount();i++)box.getChildAt(i).setEnabled(false);
            ((TextView)v).setText("Saving…");
            stopService(new Intent(this,Recorder.class));
        });
        button("Keep playing",0,v->home());
    }
    private void sessions(){
        history=true;layout();
        button("Back",0,v->home());
        for(File file:SessionFile.list(getFilesDir())){
            label(SessionFile.date(file),MINT,.071f);
            button("Send to phone",MINT,v->send(file,(TextView)v));
            button("Delete local",0,v->new AlertDialog.Builder(this).setMessage("Delete watch copy?")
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
