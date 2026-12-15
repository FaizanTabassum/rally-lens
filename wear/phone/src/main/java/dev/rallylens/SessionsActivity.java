package dev.rallylens;

import android.app.*;
import android.content.*;
import android.graphics.Color;
import android.os.Bundle;
import android.widget.*;
import java.io.*;
import java.util.concurrent.TimeUnit;
import com.google.android.gms.tasks.Tasks;
import com.google.android.gms.wearable.*;

public class SessionsActivity extends Activity {
    private LinearLayout list;
    private File selected;
    private int dp(int n){return Math.round(n*getResources().getDisplayMetrics().density);}
    private void text(String s,int size,int color){
        TextView label=new TextView(this);label.setTextSize(size);label.setTextColor(color);label.setText(s);
        label.setPadding(0,dp(10),0,dp(6));list.addView(label);
    }
    @Override public void onCreate(Bundle b){
        super.onCreate(b);if(b!=null)selected=(File)b.getSerializable("selected");render();
    }
    @Override public void onSaveInstanceState(Bundle b){super.onSaveInstanceState(b);b.putSerializable("selected",selected);}
    private void render(){
        ScrollView sc=new ScrollView(this);
        list=new LinearLayout(this);list.setOrientation(LinearLayout.VERTICAL);
        list.setPadding(dp(22),dp(15),dp(22),dp(26));sc.addView(list);setContentView(sc);
        Button back=new Button(this);back.setText("Back to Rally Lens");back.setOnClickListener(v->finish());list.addView(back);
        text("Watch sessions",24,0xffd5fb72);
        text("On your watch, open Sessions and tap Send to phone. These are wrist estimates. Gaps are sample intervals over 100 ms.",15,0xffc2d9d0);
        Button sync=new Button(this);sync.setText("Check for sessions");list.addView(sync);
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
        if(files.length==0)text("No sessions received yet",16,Color.WHITE);
        for(File file:files){
            text(SessionFile.date(file),18,Color.WHITE);
            text(getSharedPreferences("stats",0).getString(file.getName(),"Wrist recording"),15,0xffd5fb72);
            LinearLayout row=new LinearLayout(this);list.addView(row);
            Button export=new Button(this);export.setText("Export CSV");row.addView(export);
            export.setOnClickListener(v->{
                selected=file;
                startActivityForResult(new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                    .setType("text/csv").putExtra(Intent.EXTRA_TITLE,"RallyLens-"+file.getName().replace(".gz","")),7);
            });
            Button remove=new Button(this);remove.setText("Delete");row.addView(remove);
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
