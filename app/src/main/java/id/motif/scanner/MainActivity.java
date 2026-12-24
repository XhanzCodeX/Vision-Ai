package id.motif.scanner;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.view.View;
import android.widget.*;
import java.io.InputStream;
import java.util.Locale;
import org.tensorflow.lite.Interpreter;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.io.ByteArrayOutputStream;

public class MainActivity extends Activity {
    private ImageView preview;
    private ImageView reference;
    private TextView referenceLabel;
    private TextView result;
    private Interpreter model;
    private final String[] files = {"001_wood.jpg", "002_marble.jpg", "003_cream.jpg", "004_orange.jpg"};
    private final String[] names = {"001 — Wood Grain", "002 — White Marble", "003 — Cream Wood", "004 — Solid Orange"};
    private final String[] descriptions = {"Serat kayu vertikal", "Marmer putih dengan urat diagonal", "Serat kayu krem", "Warna oranye polos"};
    private final double[][] features = new double[4][];
    private int dp(int n) { return Math.round(n * getResources().getDisplayMetrics().density); }
    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        layout.setPadding(dp(18), dp(24), dp(18), dp(16));
        ScrollView scroll = new ScrollView(this); scroll.addView(layout); setContentView(scroll);
        TextView title = new TextView(this); title.setText("Motif Scanner"); title.setTextSize(26); title.setTextColor(Color.BLACK); layout.addView(title);
        TextView sub = new TextView(this); sub.setText("CNN prototipe offline • 4 referensi"); layout.addView(sub);
        preview = new ImageView(this); preview.setScaleType(ImageView.ScaleType.FIT_CENTER); preview.setBackgroundColor(0xffeeeeee);
        layout.addView(preview, new LinearLayout.LayoutParams(-1, dp(280)));
        Button gallery = new Button(this); gallery.setText("Pilih dari galeri"); layout.addView(gallery);
        gallery.setOnClickListener(v -> { Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT); i.setType("image/*"); i.addCategory(Intent.CATEGORY_OPENABLE); startActivityForResult(i, 1); });
        Button camera = new Button(this); camera.setText("Ambil foto kamera"); layout.addView(camera);
        camera.setOnClickListener(v -> { try { startActivityForResult(new Intent(MediaStore.ACTION_IMAGE_CAPTURE), 2); } catch (Exception e) { Toast.makeText(this,"Kamera tidak tersedia",Toast.LENGTH_SHORT).show(); } });
        result = new TextView(this); result.setTextSize(16); result.setPadding(0,dp(12),0,0); result.setText("Pilih gambar untuk mencocokkan motif."); layout.addView(result);
        referenceLabel = new TextView(this); referenceLabel.setTextSize(20); referenceLabel.setVisibility(View.GONE); layout.addView(referenceLabel);
        reference = new ImageView(this); reference.setScaleType(ImageView.ScaleType.FIT_CENTER); reference.setBackgroundColor(0xffeeeeee); reference.setVisibility(View.GONE); layout.addView(reference, new LinearLayout.LayoutParams(-1, dp(260)));
        try (InputStream in = getAssets().open("motif.tflite")) {
            ByteArrayOutputStream out = new ByteArrayOutputStream(); byte[] buf = new byte[8192]; int n;
            while ((n=in.read(buf))!=-1) out.write(buf,0,n);
            ByteBuffer bytes=ByteBuffer.allocateDirect(out.size()).order(ByteOrder.nativeOrder());
            bytes.put(out.toByteArray()); bytes.rewind(); model=new Interpreter(bytes);
        } catch (Exception e) { result.setText("Model AI gagal dimuat: " + e.getMessage()); }
        for (int i=0;i<files.length;i++) try (InputStream in = getAssets().open(files[i])) { features[i] = extract(BitmapFactory.decodeStream(in)); } catch (Exception e) { result.setText("Gagal membaca referensi: " + files[i]); }
    }
    @Override protected void onActivityResult(int request, int code, Intent data) {
        super.onActivityResult(request,code,data);
        if (code != RESULT_OK || data == null) return;
        try {
            Bitmap b = null;
            if (request == 1 && data.getData()!=null) {
                Uri uri = data.getData(); BitmapFactory.Options o = new BitmapFactory.Options(); o.inJustDecodeBounds=true;
                try (InputStream in=getContentResolver().openInputStream(uri)) { BitmapFactory.decodeStream(in,null,o); }
                o.inJustDecodeBounds=false; o.inSampleSize=1; while (Math.max(o.outWidth,o.outHeight)/o.inSampleSize>1024) o.inSampleSize*=2;
                try (InputStream in=getContentResolver().openInputStream(uri)) { b=BitmapFactory.decodeStream(in,null,o); }
            } else if (request == 2 && data.getExtras()!=null) b=(Bitmap)data.getExtras().get("data");
            if (b!=null) { preview.setImageBitmap(b); match(b); }
        } catch (Exception e) { result.setText("Gagal membaca gambar. Coba gambar lain."); }
    }
    // Color histogram and directional luminance gradients; no trained model.
    private double[] extract(Bitmap source) {
        Bitmap b=Bitmap.createScaledBitmap(source,96,96,true); double[] f=new double[29]; double gx=0,gy=0;
        int[] pixels=new int[96*96]; b.getPixels(pixels,0,96,0,0,96,96);
        for (int y=0;y<96;y++) for(int x=0;x<96;x++) {
            int c=pixels[y*96+x], r=Color.red(c),g=Color.green(c),bl=Color.blue(c);
            f[(r/64)*4+(g/64)] += 1.0/9216;
            f[16+bl/32] += 1.0/9216;
            f[24]+=r/255.0/9216; f[25]+=g/255.0/9216; f[26]+=bl/255.0/9216;
            int lum=(r+2*g+bl)/4;
            if(x>0) gx+=Math.abs(lum-luma(pixels[y*96+x-1]));
            if(y>0) gy+=Math.abs(lum-luma(pixels[(y-1)*96+x]));
        }
        f[27]=gx/(96*96*255); f[28]=gy/(96*96*255); return f;
    }
    private int luma(int c) { return (Color.red(c)+2*Color.green(c)+Color.blue(c))/4; }
    private double distance(double[] a,double[] b) {
        double d=0; for(int i=0;i<a.length;i++) d+=Math.abs(a[i]-b[i])*(i>=27?3:1); return d;
    }
    @Override protected void onDestroy() { if (model != null) { model.close(); model=null; } super.onDestroy(); }
    private float[] classify(Bitmap b) {
        Bitmap small=Bitmap.createScaledBitmap(b,96,96,true);
        int[] pixels=new int[96*96]; small.getPixels(pixels,0,96,0,0,96,96);
        ByteBuffer input=ByteBuffer.allocateDirect(96*96*3*4).order(ByteOrder.nativeOrder());
        for(int c:pixels) { input.putFloat(Color.red(c)/255f); input.putFloat(Color.green(c)/255f); input.putFloat(Color.blue(c)/255f); }
        input.rewind(); float[][] output=new float[1][3]; model.run(input,output); return output[0];
    }
    private void match(Bitmap b) {
        reference.setVisibility(View.GONE);
        referenceLabel.setVisibility(View.GONE);
        reference.setImageDrawable(null);
        double[] f=extract(b); double best=Double.MAX_VALUE, second=Double.MAX_VALUE; int index=-1;
        for(int i=0;i<features.length;i++) if(features[i]!=null) {
            double d=distance(f,features[i]);
            if(d<best) { second=best; best=d; index=i; }
            else if(d<second) second=d;
        }
        // Conservative prototype thresholds, not calibrated accuracy estimates.
        // Reject unknown or ambiguous images rather than always returning the nearest.
        boolean accepted=index>=0 && best<=0.22 && (second==Double.MAX_VALUE || second-best>=0.08);
        if(!accepted) {
            result.setText("Motif tidak dikenali.\nTidak ada referensi yang cukup mirip atau hasil ambigu.");
            return;
        }
        try (InputStream in=getAssets().open(files[index])) {
            Bitmap ref=BitmapFactory.decodeStream(in);
            if(ref==null) throw new java.io.IOException("Referensi tidak valid");
            reference.setImageBitmap(ref); reference.setVisibility(View.VISIBLE);
            referenceLabel.setText("Foto referensi: " + names[index]); referenceLabel.setVisibility(View.VISIBLE);
        } catch (Exception e) { result.setText("Foto referensi tidak tersedia."); return; }
        int r=(int)Math.round(f[24]*255),g=(int)Math.round(f[25]*255),bl=(int)Math.round(f[26]*255);
        String hex=String.format(Locale.US,"#%02X%02X%02X",r,g,bl);
        result.setText("Kemungkinan cocok: "+names[index]+"\n"+descriptions[index]+"\nWarna rata-rata: "+hex+"\nJarak fitur: "+String.format(Locale.US,"%.3f",best)+"\nHasil perkiraan, bukan kepastian.");
    }
}
