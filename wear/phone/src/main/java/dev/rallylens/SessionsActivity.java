package dev.rallylens;

import android.app.*;
import android.content.*;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.content.res.ColorStateList;
import android.view.Gravity;
import android.os.Bundle;
import android.widget.*;
import java.io.*;
import java.util.concurrent.TimeUnit;
import com.google.android.gms.tasks.Tasks;
import com.google.android.gms.wearable.*;

public class SessionsActivity extends Activity {
    private LinearLayout list;
    private File selected;
    private LinearLayout card;
    private int dp(int n){return Math.round(n*getResources().getDisplayMetrics().density);}
    private void card(){
        card=new LinearLayout(this);card.setOrientation(LinearLayout.VERTICAL);
        card.setPadding(dp(18),dp(10),dp(18),dp(16));
        GradientDrawable shape=new GradientDrawable();shape.setColor(getColor(R.color.surface));
        shape.setCornerRadius(dp(26));card.setBackground(shape);
        LinearLayout.LayoutParams params=new LinearLayout.LayoutParams(-1,-2);
        params.topMargin=dp(14);list.addView(card,params);
    }
    private Button action(LinearLayout parent,String title,int color){
        Button b=new Button(this);b.setAllCaps(false);b.setTextSize(15);b.setText(title);
        b.setTypeface(Typeface.DEFAULT_BOLD);b.setMinHeight(dp(48));b.setTextColor(color);
        b.setBackgroundResource(android.R.drawable.list_selector_background);
        parent.addView(b,new LinearLayout.LayoutParams(-2,-2));return b;
    }
    private void text(String s,int size,int color){
        TextView label=new TextView(this);label.setTextSize(size);label.setTextColor(color);label.setText(s);
        if(size>=18)label.setTypeface(Typeface.DEFAULT_BOLD);
        label.setPadding(0,dp(8),0,dp(8));card.addView(label);
    }
    @Override public void onCreate(Bundle b){
        super.onCreate(b);if(b!=null)selected=(File)b.getSerializable("selected");render();
    }
    @Override public void onSaveInstanceState(Bundle b){super.onSaveInstanceState(b);b.putSerializable("selected",selected);}
    private void render(){
        ScrollView sc=new ScrollView(this);
        list=new LinearLayout(this);list.setOrientation(LinearLayout.VERTICAL);
        list.setPadding(dp(16),dp(12),dp(16),dp(26));sc.addView(list);setContentView(sc);
        card=list;
        int ink=getColor(R.color.ink),accent=getColor(R.color.accent),soft=getColor(R.color.soft);
        action(list,"‹  Rally Lens",accent).setOnClickListener(v->finish());
        text("Watch sessions",29,ink);
        card();
        text("Sync from your watch",19,ink);
        text("On your watch, open Sessions and tap Send to phone. Counts are estimates. Gaps mark sample intervals over 100 ms.",15,soft);
        Button sync=action(card,"Check for sessions",Color.WHITE);
        sync.setLayoutParams(new LinearLayout.LayoutParams(-1,dp(52)));
        GradientDrawable pill=new GradientDrawable();pill.setColor(0xff285fe6);
        pill.setCornerRadius(dp(26));
        sync.setBackground(new android.graphics.drawable.RippleDrawable(
            ColorStateList.valueOf(0x44ffffff),pill,null));
        sync.setOnClickListener(v->{
            v.setEnabled(false);sync.setText("Checking…");
            new Thread(()->{
                try{
                    DataItemBuffer items=Tasks.await(Wearable.getDataClient(this).getDataItems(),15,TimeUnit.SECONDS);
                    try{for(DataItem item:items)WatchInbox.receive(this,item);}finally{items.release();}
                }catch(Exception e){runOnUiThread(()->toast("Check the watch connection and retry"));}
                runOnUiThread(()->{if(!isDestroyed())render();});
            }).start();
        });
        File[] files=SessionFile.list(WatchInbox.dir(this));
        if(files.length==0)text("No sessions received yet",15,soft);
        for(File file:files){
            card();text(SessionFile.date(file),19,ink);
            text(getSharedPreferences("stats",0).getString(file.getName(),"Wrist recording"),15,soft);
            LinearLayout row=new LinearLayout(this);row.setGravity(Gravity.CENTER_HORIZONTAL);card.addView(row);
            Button export=action(row,"Export CSV",accent);
            export.setOnClickListener(v->{
                selected=file;
                startActivityForResult(new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                    .setType("text/csv").putExtra(Intent.EXTRA_TITLE,"RallyLens-"+file.getName().replace(".gz","")),7);
            });
            Button remove=action(row,"Delete",getColor(R.color.danger));
            remove.setOnClickListener(v->new AlertDialog.Builder(this).setMessage("Delete this phone copy?")
                .setNegativeButton("Cancel",null).setPositiveButton("Delete",(d,id)->{
                    if(file.delete())getSharedPreferences("stats",0).edit().remove(file.getName()).apply();
                    else toast("Could not delete");
                    render();
                }).show());
        }
    }
    private void toast(String s){Toast.makeText(this,s,Toast.LENGTH_LONG).show();}
    @Override protected void onActivityResult(int code,int result,Intent data){
        super.onActivityResult(code,result,data);
        if(code!=7||result!=RESULT_OK||data==null||selected==null)return;
        File file=selected;
        new Thread(()->{
            try(InputStream in=new java.util.zip.GZIPInputStream(new FileInputStream(file));
                OutputStream out=getContentResolver().openOutputStream(data.getData())){
                byte[] buf=new byte[32768];
                for(int n;(n=in.read(buf))!=-1;)out.write(buf,0,n);
            }catch(Exception e){runOnUiThread(()->toast("Export failed"));return;}
            runOnUiThread(()->toast("CSV saved"));
        }).start();
    }
}
