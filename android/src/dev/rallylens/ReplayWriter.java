package dev.rallylens;

import android.content.*;
import android.graphics.*;
import android.media.*;
import android.net.Uri;
import android.os.Build;
import android.provider.MediaStore;
import android.util.Base64;
import android.webkit.JavascriptInterface;
import java.io.*;
import java.nio.ByteBuffer;
import java.util.*;
import java.util.concurrent.atomic.AtomicBoolean;

/** Only accepts a bounded set of JPEG frames. No file names or paths from JS. */
public final class ReplayWriter {
    private final Context app;
    private final PracticeActivity activity;
    private final AtomicBoolean busy=new AtomicBoolean();
    private final List<byte[]> frames=new ArrayList<>();
    private final List<Long> timestamps=new ArrayList<>();
    ReplayWriter(PracticeActivity owner){activity=owner;app=owner.getApplicationContext();}
    // Overwrite one record per swing so relabelling never duplicates examples.
    @JavascriptInterface public synchronized boolean review(String payload){
        if(payload==null||payload.length()>18000)return false;
        try{
            org.json.JSONObject obj=new org.json.JSONObject(payload);
            String id=obj.getString("id");
            if(!id.matches("[0-9]{13}-[0-9]{1,6}")||!id.startsWith(obj.getLong("match")+"-"))return false;
            File root=app.getExternalFilesDir(null);
            if(root==null)return false;
            File dir=new File(root,"reviews");
            if(!dir.isDirectory()&&!dir.mkdirs())return false;
            android.util.AtomicFile file=new android.util.AtomicFile(new File(dir,id+".json"));
            FileOutputStream out=file.startWrite();
            try{
                out.write(obj.toString().getBytes(java.nio.charset.StandardCharsets.UTF_8));
                file.finishWrite(out);
            }catch(IOException e){file.failWrite(out);return false;}
            return true;
        }catch(Exception ex){return false;}
    }
    @JavascriptInterface public synchronized boolean begin(){
        if(busy.get()||Build.VERSION.SDK_INT<29)return false;
        frames.clear();timestamps.clear();return true;
    }
    @JavascriptInterface public synchronized boolean frame(String jpeg,int millis){
        if(busy.get()||frames.size()>=90||jpeg==null||jpeg.length()>350000||millis<0||millis>6000)return false;
        try{
            byte[] data=Base64.decode(jpeg,Base64.NO_WRAP);
            BitmapFactory.Options opts=new BitmapFactory.Options();
            opts.inJustDecodeBounds=true;
            BitmapFactory.decodeByteArray(data,0,data.length,opts);
            if(opts.outWidth!=640||opts.outHeight!=360||!"image/jpeg".equals(opts.outMimeType))return false;
            long pts=millis*1000L;
            if(!timestamps.isEmpty()&&pts<=timestamps.get(timestamps.size()-1))return false;
            frames.add(data);timestamps.add(pts);return true;
        }catch(RuntimeException ex){return false;}
    }
    @JavascriptInterface public synchronized boolean finish(){
        if(frames.size()<2||Build.VERSION.SDK_INT<29||!busy.compareAndSet(false,true))return false;
        new Thread(()->{
            boolean ok=false;
            File temp=null;
            try{
                temp=File.createTempFile("rally-", ".mp4",app.getCacheDir());
                encode(temp);
                publish(temp);
                ok=true;
            }catch(Exception error){android.util.Log.w("RallyLens","Replay export failed",error);}
            finally{
                if(temp!=null)temp.delete();
                synchronized(this){frames.clear();timestamps.clear();busy.set(false);}
                activity.replayFinished(ok);
            }
        },"ReplayExport").start();
        return true;
    }
    private void publish(File file)throws IOException{
        ContentResolver resolver=app.getContentResolver();
        ContentValues values=new ContentValues();
        values.put(MediaStore.Video.Media.DISPLAY_NAME,"RallyLens-"+System.currentTimeMillis()+".mp4");
        values.put(MediaStore.Video.Media.MIME_TYPE,"video/mp4");
        values.put(MediaStore.Video.Media.RELATIVE_PATH,"Movies/Rally Lens");
        values.put(MediaStore.Video.Media.IS_PENDING,1);
        Uri uri=resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI,values);
        if(uri==null)throw new IOException("No gallery entry");
        boolean done=false;
        try{
            try(InputStream in=new FileInputStream(file);OutputStream out=resolver.openOutputStream(uri)){
                if(out==null)throw new IOException("Storage unavailable");
                byte[] buf=new byte[65536];
                for(int n;(n=in.read(buf))>0;)out.write(buf,0,n);
            }
            values.clear();values.put(MediaStore.Video.Media.IS_PENDING,0);
            if(resolver.update(uri,values,null,null)!=1)throw new IOException("Publish failed");
            done=true;
        }finally{if(!done)resolver.delete(uri,null,null);}
    }
    private void encode(File file)throws IOException{
        MediaFormat fmt=MediaFormat.createVideoFormat("video/avc",640,360);
        fmt.setInteger(MediaFormat.KEY_COLOR_FORMAT,MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible);
        fmt.setInteger(MediaFormat.KEY_BIT_RATE,2200000);
        fmt.setInteger(MediaFormat.KEY_FRAME_RATE,15);
        fmt.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL,1);
        MediaCodec codec=MediaCodec.createEncoderByType("video/avc");
        MediaMuxer mux=null;
        try{
            mux=new MediaMuxer(file.getAbsolutePath(),MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
            codec.configure(fmt,null,null,MediaCodec.CONFIGURE_FLAG_ENCODE);
            codec.start();
            MediaCodec.BufferInfo info=new MediaCodec.BufferInfo();
            int index=0,track=-1,written=0;
            int[] pixels=new int[640*360];
            long limit=android.os.SystemClock.elapsedRealtime()+30000;
            while(true){
                if(android.os.SystemClock.elapsedRealtime()>limit)throw new IOException("Encoder timeout");
                if(index<=frames.size()){
                    int slot=codec.dequeueInputBuffer(5000);
                    if(slot>=0){
                        if(index==frames.size()){
                            codec.queueInputBuffer(slot,0,0,timestamps.get(index-1)+66667,MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                        }else{
                            byte[] bytes=frames.get(index);
                            Bitmap bmp=BitmapFactory.decodeByteArray(bytes,0,bytes.length);
                            bmp.getPixels(pixels,0,640,0,0,640,360);bmp.recycle();
                            Image img=codec.getInputImage(slot);
                            if(img==null)throw new IOException("Missing YUV input");
                            fill(img.getPlanes(),pixels);
                            codec.queueInputBuffer(slot,0,640*360*3/2,timestamps.get(index),0);
                        }
                        index++;
                    }
                }
                int slot=codec.dequeueOutputBuffer(info,5000);
                if(slot==MediaCodec.INFO_OUTPUT_FORMAT_CHANGED){
                    track=mux.addTrack(codec.getOutputFormat());mux.start();
                }else if(slot>=0){
                    if(info.size>0&&(info.flags&MediaCodec.BUFFER_FLAG_CODEC_CONFIG)==0){
                        mux.writeSampleData(track,codec.getOutputBuffer(slot),info);written++;
                    }
                    codec.releaseOutputBuffer(slot,false);
                    if((info.flags&MediaCodec.BUFFER_FLAG_END_OF_STREAM)!=0)break;
                }
            }
            if(written<2)throw new IOException("Missing frames");
            mux.stop();
        }finally{codec.release();if(mux!=null)mux.release();}
    }
    private static void fill(Image.Plane[] planes,int[] pixels){
        for(int k=0;k<3;k++){
            Image.Plane p=planes[k];
            ByteBuffer b=p.getBuffer();
            int step=k==0?1:2,stride=p.getPixelStride();
            for(int y=0;y<360;y+=step){
                int off=b.position()+(y/step)*p.getRowStride();
                for(int x=0;x<640;x+=step){
                    int c=pixels[y*640+x],r=(c>>16)&255,g=(c>>8)&255,v=c&255;
                    int val=k==0?16+((66*r+129*g+25*v+128)>>8):
                        k==1?128+((-38*r-74*g+112*v+128)>>8):128+((112*r-94*g-18*v+128)>>8);
                    b.put(off,(byte)val);off+=stride;
                }
            }
        }
    }
}
