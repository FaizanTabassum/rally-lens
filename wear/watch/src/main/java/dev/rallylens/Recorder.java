package dev.rallylens;

import android.app.*;
import android.content.*;
import android.hardware.*;
import android.os.*;
import java.io.*;
import java.util.zip.GZIPOutputStream;

public class Recorder extends Service implements SensorEventListener {
    static volatile boolean active;
    static volatile String status="";
    static volatile int swings;
    static volatile long started,rows;
    private final Burst burst=new Burst();
    private SensorManager sensors;
    private HandlerThread thread;
    private Handler io;
    private BufferedWriter out;
    private PowerManager.WakeLock wake;
    private long origin,epoch;
    private File file,temp;
    private boolean broken;
    public IBinder onBind(Intent i){return null;}
    @Override public int onStartCommand(Intent intent,int flags,int id){
        if(active)return START_NOT_STICKY;
        getSystemService(NotificationManager.class).createNotificationChannel(
            new NotificationChannel("motion","Wrist recording",NotificationManager.IMPORTANCE_LOW));
        PendingIntent open=PendingIntent.getActivity(this,0,new Intent(this,WatchActivity.class),PendingIntent.FLAG_IMMUTABLE);
        startForeground(10,new Notification.Builder(this,"motion").setSmallIcon(R.drawable.motion)
            .setContentTitle("Recording wrist motion").setContentText("Tap to end match")
            .setOngoing(true).setContentIntent(open).build());
        sensors=getSystemService(SensorManager.class);
        Sensor a=sensors.getDefaultSensor(Sensor.TYPE_ACCELEROMETER),g=sensors.getDefaultSensor(Sensor.TYPE_GYROSCOPE);
        if(a==null||g==null){status="Accelerometer and gyro required";stopSelf();return START_NOT_STICKY;}
        active=true;swings=0;rows=0;status="";
        started=SystemClock.elapsedRealtime();
        epoch=System.currentTimeMillis();origin=SystemClock.elapsedRealtimeNanos();
        file=new File(getFilesDir(),SessionFile.name(epoch));
        temp=new File(getFilesDir(),epoch+".partial");
        wake=getSystemService(PowerManager.class).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK,"RallyLens:Motion");
        wake.acquire(3*60*60*1000L);
        thread=new HandlerThread("WristIO");thread.start();io=new Handler(thread.getLooper());
        String wrist=intent.getBooleanExtra("left",false)?"left":"right";
        int rotation=getSystemService(android.view.WindowManager.class).getDefaultDisplay().getRotation()*90;
        io.post(()->{
            try{
                out=new BufferedWriter(new OutputStreamWriter(new GZIPOutputStream(new FileOutputStream(temp),32768),"UTF-8"),32768);
                out.write("# RallyLens v1,epoch_ms="+epoch+",origin_ns="+origin+",wrist="+wrist+
                    ",rotation_deg="+rotation+",device="+Build.MANUFACTURER+" "+Build.MODEL+
                    ",accel=m/s^2,gyro=rad/s,requested_hz=100\n");
                out.write("elapsed_ns,sensor,interval_ns,x,y,z,swing_candidate\n");
                if(!sensors.registerListener(this,a,10000,io)||!sensors.registerListener(this,g,10000,io))fail();
            }catch(Exception ex){fail();}
        });
        io.postDelayed(()->{if(rows==0||burst.lastA<0||burst.lastG<0)fail();},5000);
        io.postDelayed(this::stopSelf,3*60*60*1000L-10000);
        return START_NOT_STICKY;
    }
    void fail(){broken=true;status="Recording error · check sensors and space";stopSelf();}
    public void onAccuracyChanged(Sensor s,int accuracy){}
    public void onSensorChanged(SensorEvent e){
        if(out==null||broken||e.timestamp<origin)return;
        boolean a=e.sensor.getType()==Sensor.TYPE_ACCELEROMETER;
        long prev=a?burst.lastA:burst.lastG;
        if(e.timestamp<=prev)return;
        float x=e.values[0],y=e.values[1],z=e.values[2];
        boolean hit=burst.add(a,e.timestamp,x,y,z);
        swings=burst.count;
        try{
            out.write((e.timestamp-origin)+","+(a?"A":"G")+","+(prev<0?0:e.timestamp-prev)+","+x+","+y+","+z+","+(hit?1:0)+"\n");
            if(++rows%1000==0&&temp.length()>SessionFile.MAX-524288)stopSelf();
        }catch(IOException ex){fail();}
    }
    @Override public void onDestroy(){
        if(io!=null)io.post(()->{
            sensors.unregisterListener(this);
            try{
                if(out!=null){
                    out.write("# summary,"+swings+" swing candidates · "+SessionFile.time(SystemClock.elapsedRealtime()-started)+
                        " · "+rows+" samples · "+burst.gaps+" gaps\n");
                    out.close();out=null;
                }
                if(!broken&&rows>0&&burst.lastA>=0&&burst.lastG>=0&&temp.renameTo(file)){
                    status=swings+" swings · saved";
                }else if(!broken){status="Too short to save";temp.delete();}
            }catch(IOException ex){status="Could not save session";}
            finally{
                if(wake!=null&&wake.isHeld())wake.release();
                thread.quitSafely();active=false;
            }
        });
        super.onDestroy();
    }
}
