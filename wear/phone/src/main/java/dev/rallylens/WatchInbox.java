package dev.rallylens;

import android.content.*;
import com.google.android.gms.tasks.Tasks;
import com.google.android.gms.wearable.*;
import java.io.*;
import java.util.concurrent.TimeUnit;

public class WatchInbox extends WearableListenerService {
    static File dir(Context c){
        File root=new File(c.getFilesDir(),"wrist");
        root.mkdirs();return root;
    }
    @Override public void onDataChanged(DataEventBuffer events){
        for(DataEvent e:events)if(e.getType()==DataEvent.TYPE_CHANGED)receive(this,e.getDataItem());
    }
    static synchronized void receive(Context c,DataItem item){
        String path=item.getUri().getPath();
        if(path==null||!path.matches("/rally/v1/[0-9]{13}\\.csv\\.gz"))return;
        File file=new File(dir(c),path.substring(SessionFile.PATH.length()));
        File temp=new File(dir(c),file.getName()+".incoming");
        try{
            DataMap data=DataMapItem.fromDataItem(item).getDataMap();
            long size=data.getLong("bytes");
            if(size<=0||size>SessionFile.MAX)return;
            DataClient client=Wearable.getDataClient(c);
            if(!file.isFile()){
                DataClient.GetFdForAssetResponse fd=Tasks.await(client.getFdForAsset(data.getAsset("samples")),45,TimeUnit.SECONDS);
                try(InputStream in=fd.getInputStream();OutputStream out=new FileOutputStream(temp)){
                    long received=0;byte[] buffer=new byte[32768];
                    for(int n;(n=in.read(buffer))!=-1;){
                        received+=n;
                        if(received>size)throw new IOException("Oversized");
                        out.write(buffer,0,n);
                    }
                    if(received!=size)throw new IOException("Truncated");
                }finally{fd.release();}
                String summary=SessionFile.summary(temp);
                if(!temp.renameTo(file))throw new IOException("Save failed");
                c.getSharedPreferences("stats",0).edit().putString(file.getName(),summary).apply();
            }
            client.deleteDataItems(item.getUri());
        }catch(Exception ex){android.util.Log.w("RallyLens","Watch transfer incomplete",ex);}
        finally{temp.delete();}
    }
}
