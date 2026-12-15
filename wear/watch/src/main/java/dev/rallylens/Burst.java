package dev.rallylens;

// A candidate requires a burst on both sensors and a quiet reset.
final class Burst {
    long lastA=-1,lastG=-1,lastHit=-1,quiet=-1;
    double accel,gyro,peak;
    boolean armed=true;
    int count,gaps;
    boolean add(boolean a,long ns,double x,double y,double z){
        long previous=a?lastA:lastG;
        if(previous>=ns)return false;
        if(previous>=0&&ns-previous>100_000_000L)gaps++;
        double size=Math.sqrt(x*x+y*y+z*z);
        if(a){lastA=ns;accel=size;}else{lastG=ns;gyro=size;peak=Math.max(peak,size);}
        if(lastA<0||lastG<0||Math.abs(lastG-lastA)>70_000_000L)return false;
        if(gyro<3.2&&accel<17){
            if(quiet<0)quiet=ns;
            if(ns-quiet>=70_000_000L)armed=true;
        }else quiet=-1;
        if(armed&&gyro>=7.0&&accel>=19.0&&(lastHit<0||ns-lastHit>=360_000_000L)){
            lastHit=ns;armed=false;count++;return true;
        }
        return false;
    }
}
