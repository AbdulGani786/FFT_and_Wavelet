
from scipy.interpolate import InterpolatedUnivariateSpline
from scipy.interpolate import make_interp_spline
from scipy.signal import savgol_filter
import math
import shap
from scipy.signal import find_peaks
import numpy as np
from astropy.table import Table
from scipy.fft import fft,fftfreq
from scipy.fft import rfft,rfftfreq
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score
from sklearn import preprocessing
from waveletFunctions import wavelet, wave_signif
from matplotlib.gridspec import GridSpec
import matplotlib.ticker as ticker
import matplotlib.mlab as mlab
from mpl_toolkits.axes_grid1 import make_axes_locatable
plt.rcParams['figure.figsize']=(12,5)
Magnetic_field = Table.read("hmi x_20110309.txt",format = "ascii")
velocity = Table.read("doppler x_20110309.txt",format ="ascii")
#mfevent - corresponds to magnetic field 
#devent - corresponds to doppler events
mfevent1=[]
mfevent2=[]
mfevent3=[]
mfevent4=[]
mfevent5=[]
mfevent6=[]
devent1=[]
devent2=[]
devent3=[]
devent4=[]
devent5=[]
devent6=[]
mfevent1.extend(Magnetic_field["col3"])
mfevent2.extend(Magnetic_field["col4"])
mfevent3.extend(Magnetic_field["col5"])
mfevent4.extend(Magnetic_field["col6"])
mfevent5.extend(Magnetic_field["col7"])
mfevent6.extend(Magnetic_field["col8"])
devent1.extend(velocity["col3"])
devent2.extend(velocity["col4"])
devent3.extend(velocity["col5"])
devent4.extend(velocity["col6"])
devent5.extend(velocity["col7"])
devent6.extend(velocity["col8"])
date=[]
time=[]
time.extend(velocity["col2"])
date.extend(velocity["col1"])
#finding total data points
time2=[]
time1=np.linspace(0,10667,len(time))    
#print(time1)
l = ["073034", "102819"] 
start = l[0]
end = l[-1]
final_list = []
while(start != end):
	tmp = start
	h = (int)(tmp[0:2])
	m = (int)(tmp[2:4])
	s = (int)(tmp[4:6])
	s+=1
	if(s==60):
		m+=1
		s=0
	if(m==60):
		h+=1
		m=0
	tmp = "" + str(h).rjust(2,"0") + str(m).rjust(2,"0") + str(s).rjust(2,"0")
	final_list.append(tmp)
    
	start = tmp  
c=0    
#print(final_list)    
for i in range(len(final_list)):
    if(final_list[i]=="085649"):
        c=i+1
    time2.append(i)
#interpolation function
def interpol(time,event,time_new):
    interpol_funct=InterpolatedUnivariateSpline(time,event,k=2)
    interpolated_Data=interpol_funct(time_new)
    return interpolated_Data
#smoothing using Savitzky golay filter
def smooth(event,num_coff,poly_order):
    y=np.array(event)
    ynew=savgol_filter(y,num_coff,poly_order)
    return ynew 
#finding the trend in the data 
def find_trend(x_axis,y_axis,Poly_degree):
    X=np.reshape(x_axis,(len(x_axis),1))
    pf=PolynomialFeatures(degree=Poly_degree)
    Xp=pf.fit_transform(X)
    md2=LinearRegression()
    md2.fit(Xp,y_axis)
    trend=md2.predict(Xp)
    r=r2_score(y_axis,trend)
    return trend,r
#detrending 
def dtrend(trended_data,trend):
    detrended_Data=[trended_data[i]-trend[i] for i in range(len(trended_data))]
    return detrended_Data
#performing FFT technique
def Fourier_Transform(data,time_interval):
    a=rfft(data,norm="forward")
    b=len(data)
    xf=rfftfreq(b,time_interval)
    return xf,a
#mean subtraction
def normalization(y_axis):
    mean=np.mean(y_axis)
    sd=np.std(y_axis)
    normalized_arr=[(y_axis[i]-mean) for i in range(len(y_axis))]
    return normalized_arr
#for plotting FFT
def plotting(xf2,a1,a2,title):
    truncXf=[]
    truncyf1=[]
    truncyf2=[]
    fig, ay1=plt.subplots()
    ay2=ay1.twinx()
    for i in range(len(xf2)):
        if(xf2[i]<=0.035):
            truncXf.append(xf2[i])
            truncyf1.append(a1[i])
            truncyf2.append(a2[i])
    curve1=ay1.plot(truncXf,np.abs(truncyf1),label="velocity",color="k")
    curve2=ay2.plot(truncXf,np.abs(truncyf2),label="magnetic field",color="r")
    curves=[curve1,curve2]
    ay1.legend()
    ay2.legend()
    ay1.set_ylabel("velocity",color="k")
    ay2.set_ylabel("magnetic field",color="r")
    ay1.set_xlabel("frequency[hz]",color="b")
    fig.suptitle(title)
    #start, end = ay1.get_xlim()
    #print(start,end)
    ay1.xaxis.set_ticks(np.arange(0,0.035,0.005))
    y_std=np.std(a1)
    plt.plot(truncXf,[y_std for i in range(len(truncXf))],color="k",linestyle="dashed")
    plt.plot(truncXf,[np.std(a2) for i in range(len(truncXf))],color="r",linestyle="dashed")
    
#Final Computation , here just enter the data and get the FFT 
def FFT_Analysis(time,time_new,data_vel,data_mf):
    interpolated_data_vel=interpol(time,data_vel,time_new)
    interpolated_data_mf=interpol(time,data_mf,time_new)
    Smooth_data_vel=smooth(interpolated_data_vel,4,3)
    Smooth_data_mf=smooth(interpolated_data_mf,4,3)
    #normalized_data_vel=normalization(Smooth_data_vel)
    #normalized_data_mf=normalization(Smooth_data_mf)
    trend_vel,score_vel=find_trend(time_new,Smooth_data_vel,4)
    trend_mf,score_mf=find_trend(time_new,Smooth_data_mf,4)
    detrended_data_vel=dtrend(normalized_data_vel,trend_vel)
    detrended_data_mf=dtrend(normalized_data_mf,trend_mf)
    pre_time1,post_time1,pre_time2,post_time2,pre_vel,post_vel,pre_mf,post_mf=Pre_post(time,time_new,detrended_data_vel,detrended_data_mf)
    xv1_pre_vel,yv1_pre_vel=Fourier_Transform(pre_vel,1)
    xv1_pre_mf,yv1_pre_mf=Fourier_Transform(pre_mf,1)
    xv1_post_vel,yv1_post_vel=Fourier_Transform(post_vel,1)
    xv1_post_mf,yv1_post_mf=Fourier_Transform(post_mf,1)
    xv1,yv1=Fourier_Transform(detrended_data_vel,1)
    xv2,yv2=Fourier_Transform(detrended_data_mf,1)
    plotting(xv1,yv1,yv2,"FFT for the whole duration of time (from 7:30 UT to 10:30UT)")
    plt.show()
    plotting(xv1,yv1_pre_vel,yv1_pre_mf,"FFT for the pre-Flare (from 7:30 UT to 8:56UT)")
    plt.show()
    plotting(xv1,yv1_post_vel,yv1_post_mf,"FFT for the pre-Flare (from 8:57 UT to 10:30UT)")
    plt.show()
# for plotting time series    
def plot_time(time,time_new,data_vel,data_mf):
    interpolated_data_vel=interpol(time,data_vel,time_new)
    interpolated_data_mf=interpol(time,data_mf,time_new)
    Smooth_data_vel=smooth(interpolated_data_vel,4,3)
    Smooth_data_mf=smooth(interpolated_data_mf,4,3)
    normalized_data_vel=normalization(Smooth_data_vel)
    normalized_data_mf=normalization(Smooth_data_mf)
    pre_time1,post_time1,pre_time2,post_time2,pre_vel,post_vel,pre_mf,post_mf=Pre_post(time,time_new,normalized_data_vel,normalized_data_mf)
    fig, ay1 = plt.subplots()
    ay2=ay1.twinx()
    curve1=ay1.plot(time_new,Smooth_data_vel,label="velocity",color="k")
    curve2=ay2.plot(time_new,Smooth_data_mf,label="magnetic field",color="r")
    curves=[curve1,curve2]
    fig.suptitle("FFT for the whole duration of time (from 7:30 UT to 10:30UT)")
    ay1.legend()
    ay2.legend()
    ay1.set_ylabel("velocity",color="k")
    ay2.set_ylabel("magnetic field",color="r")
    ay1.set_xlabel("time",color="b")
    plt.show()
    fig2,ayy1=plt.subplots()
    ayy2=ayy1.twinx()
    curve1_pre=ayy1.plot(pre_time2,pre_vel,color="k")
    curve2_post=ayy2.plot(pre_time2,pre_mf,color="r")
    plt.show()
    fig3,ayyy1=plt.subplots()
    ayyy2=ayyy1.twinx()
    curve1_post=ayyy1.plot(post_time2,post_vel,color="k")
    curve2_post=ayyy2.plot(post_time2,post_mf,color="r")
    plt.show()
# dividing the time in pre and post flare 
def Pre_post(time1,time2,data_vel,data_mf):
    pre_flare_time1=[]
    post_flare_time1=[]
    pre_flare_time2=[]
    post_flare_time2=[]
    pre_flare_data_vel=[]
    post_flare_data_vel=[]
    pre_flare_data_mf=[]
    post_flare_data_mf=[]
    for i in range(108):
        pre_flare_time1.append(i)
    for i in range(108,228):
        post_flare_time1.append(i)
    for i in range(5209):
        pre_flare_time2.append(i)
        pre_flare_data_vel.append(data_vel[i])
        pre_flare_data_mf.append(data_mf[i])
    for i in range(5209,10666):
        post_flare_time2.append(i)
        post_flare_data_vel.append(data_vel[i])
        post_flare_data_mf.append(data_mf[i])
    return pre_flare_time1,post_flare_time1,pre_flare_time2,post_flare_time2,pre_flare_data_vel,post_flare_data_vel,pre_flare_data_mf,post_flare_data_mf   
#plot_time(time1,time2,devent1,mfevent1)
#FFT_Analysis(time1,time2,devent1,mfevent1)
#FFT_Analysis(time1,time2,devent2,mfevent2)
#FFT_Analysis(time1,time2,devent3,mfevent3)
#FFT_Analysis(time1,time2,devent4,mfevent4)
#FFT_Analysis(time1,time2,devent5,mfevent5)
#FFT_Analysis(time1,time2,devent6,mfevent6)






    


#---------- for first half 
time_trunc1=[time2[i] for i in range(6000,10667)] #truncking the time before the flare
interpolate_vel_pf1=interpol(time1,mfevent4,time_trunc1)
sst_normal=normalization(interpolate_vel_pf1)
trend_vel1_pf1,score=find_trend(time_trunc1,sst_normal,4)
print(score)
dtrend_sst=dtrend(sst_normal,trend_vel1_pf1)
sst=dtrend_sst
#plt.plot(time_trunc1,dtrend_sst)
#plt.show()
variance=np.std(sst)**2
print("variance",variance)
if 0:
    variance=1.0
    sst=sst/np.std(sst,ddof=1)
n=len(sst)
dt=1
xlim=([6000,10667])#plotting range
pad = 1  # pad the time series with zeroes (recommended)
dj = 0.25  # this will do 4 sub-octaves per octave
s0 = 1.5*dt  # this says start at a scale of 6 months
j1 =9/ dj  # this says do 7 powers-of-two with dj sub-octaves each
lag1 = 0.72  # lag-1 autocorrelation for red noise background
print("lag1 = ", lag1)
mother = 'MORLET'
# Wavelet transform:
wave, period, scale, coi = wavelet(sst, dt, pad, dj, s0, j1, mother)
#print(scale)
#print(len(period))
period_new = [period[i]/60 for i in range(len(period))] 
power = (np.abs(wave)) ** 2  # compute wavelet power spectrum
#print(len(power))

period_final=[]
for i in range(len(period_new)):
    if(period_new[i]<14.0):
        period_final.append(period_new[i])        
power_final=[power[i] for i in range(len(period_final))]
#print(len(period_final))
#print(len(power_final))
global_ws = (np.sum(power, axis=1) / n)  # time_trunc1-average over all time_trunc1s
# Significance levels:
signif = wave_signif(([variance]), dt=dt, sigtest=0, scale=scale,
    lag1=lag1, mother=mother)
sig95 = signif[:, np.newaxis].dot(np.ones(n)[np.newaxis, :])  # expand signif --> (J+1)x(N) array
sig95 = power / sig95  # where ratio > 1, power is significant
sig95_new=[]
#for i in range(35):
    #sig95_new.append(sig95[i])
#print(sig95_new)    
# Global wavelet spectrum & significance levels:
dof = n - scale  # the -scale corrects for padding at edges
global_signif = wave_signif(variance, dt=dt, scale=scale, sigtest=1,
    lag1=lag1, dof=dof, mother=mother)

# Scale-average between El Nino periods of 2--8 years
avg = np.logical_and(scale >= 2, scale < 8)
Cdelta = 0.776  # this is for the MORLET wavelet
scale_avg = scale[:, np.newaxis].dot(np.ones(n)[np.newaxis, :])  # expand scale --> (J+1)x(N) array
scale_avg = power / scale_avg  # [Eqn(24)]
scale_avg = dj * dt / Cdelta * sum(scale_avg[avg, :])  # [Eqn(24)]
scaleavg_signif = wave_signif(variance, dt=dt, scale=scale, sigtest=2,
    lag1=lag1, dof=([2,7.9]), mother=mother)

#------------------------------------------------------ Plotting

fig = plt.figure(figsize=(20, 15))
gs = fig.add_gridspec(8, 10, hspace=2.5, wspace=1.5)
plt.subplots_adjust(left=0.1, bottom=0.05, right=0.9, top=0.95, wspace=0, hspace=0)
ax1=fig.add_subplot(gs[0:4,0:10])
left,bottom,width,height=[0.45,0.83,0.4,0.1]
ax_new=fig.add_axes([left,bottom,width,height])
ax1.plot(time_trunc1, sst_normal, 'r')
ax_new.plot(time_trunc1,sst,'r')
ax_new.legend(["detrended plot",],loc="upper right")

ax1.set_xlim(xlim[:])
ax1.set_ylim(-1*500,500)
ax1.set_xlabel('time period from 7:30 UT to 10:30 UT',fontsize=20)
ax1.set_ylabel('Signal',fontsize=20)
ax1.legend(["original signal","trend"],loc='lower right')
ax1.tick_params(axis="x",labelsize=14)
ax1.tick_params(axis="y",labelsize=14)
fig.suptitle("Pre-Flare",fontsize=25)

#------contour plot wavelet power spectrum
ax2=fig.add_subplot(gs[4:8,0:4])
levels=[0,0.5,1,2,4,5,6,7,8,10,15,19,28,57,999]
mycmap2=plt.get_cmap('binary')
CS=ax2.contourf(time_trunc1, period_new, power, 22)
im=ax2.contourf(CS, cmap=mycmap2)

#ax2.set_ticklabel_format(axis='y',style='plain')

#-------global wavelet
ax3=fig.add_subplot(gs[4:8,4:7])
X_=np.linspace(np.array(period_new).min(),np.array(period_new).max())
Smooth_globalws=interpol(period_new,global_ws,X_)
ax3.plot(Smooth_globalws,X_)
ax3.plot(global_signif, period_new, '--')
ax3.set_xlabel("Power",fontsize=20)
ax3.set_ylabel("periods(min)",fontsize=20)
ax3.set_title("global wavelet spectrum",fontsize=20)
ax3.set_xlim([0,1.25*np.max(Smooth_globalws)])
ax3.tick_params(axis="x",labelsize=14)
ax3.tick_params(axis="y",labelsize=14)
ax3.set_ylim([np.min(period_new), np.max(period_new)])
plt.show()
















#---------- for second half 
time_trunc1=[time2[i] for i in range(6000,10667)]
interpolate_vel_pf1=interpol(time1,mfevent1,time_trunc1)
smooth=smooth(interpolate_vel_pf1,4,3)
interpolate_vel_pf1=smooth
sst_normal=normalization(interpolate_vel_pf1)
trend_vel1_pf1,score=find_trend(time_trunc1,sst_normal,4)
print(score)
dtrend_sst=dtrend(sst_normal,trend_vel1_pf1)
sst=dtrend_sst
#plt.plot(time_trunc1,dtrend_sst)
#plt.show()
variance=np.std(sst)**2
print("variance",variance)
if 0:
    variance=1.0
    sst=sst/np.std(sst,ddof=1)
n=len(sst)
print(n)
dt=1
xlim=([6000,10667])#plotting range
pad = 1  # pad the time series with zeroes (recommended)
dj = 0.25  # this will do 4 sub-octaves per octave
s0 = 1.5*dt  # this says start at a scale of 6 months
j1 =9/ dj  # this says do 7 powers-of-two with dj sub-octaves each
lag = 0.72  # lag-1 autocorrelation for red noise background
print("lag1 = ", lag1)
mother = 'MORLET'
# Wavelet transform:
wave, period, scale, coi = wavelet(sst, dt, pad, dj, s0, j1, mother)
#print(scale)
#print(len(period))
period_new = [period[i]/60 for i in range(len(period))] 
power = (np.abs(wave)) ** 2  # compute wavelet power spectrum
#print(len(power))

period_final=[]
for i in range(len(period_new)):
    if(period_new[i]<14.0):
        period_final.append(period_new[i])        
power_final=[power[i] for i in range(len(period_final))]
#print(len(period_final))
#print(len(power_final))
global_ws = (np.sum(power, axis=1) / n)  # time_trunc1-average over all time_trunc1s
# Significance levels:
signif = wave_signif(([variance]), dt=dt, sigtest=0, scale=scale,
    lag1=lag1, mother=mother)
sig95 = signif[:, np.newaxis].dot(np.ones(n)[np.newaxis, :])  # expand signif --> (J+1)x(N) array
sig95 = power / sig95  # where ratio > 1, power is significant
sig95_new=[]
#for i in range(35):
    #sig95_new.append(sig95[i])
#print(sig95_new)    
# Global wavelet spectrum & significance levels:
dof = n - scale  # the -scale corrects for padding at edges
global_signif = wave_signif(variance, dt=dt, scale=scale, sigtest=1,
    lag1=lag1, dof=dof, mother=mother)

# Scale-average between El Nino periods of 2--8 years
avg = np.logical_and(scale >= 2, scale < 8)
Cdelta = 0.776  # this is for the MORLET wavelet
scale_avg = scale[:, np.newaxis].dot(np.ones(n)[np.newaxis, :])  # expand scale --> (J+1)x(N) array
scale_avg = power / scale_avg  # [Eqn(24)]
scale_avg = dj * dt / Cdelta * sum(scale_avg[avg, :])  # [Eqn(24)]
scaleavg_signif = wave_signif(variance, dt=dt, scale=scale, sigtest=2,
    lag1=lag1, dof=([2,7.9]), mother=mother)

#------------------------------------------------------ Plotting

fig = plt.figure(figsize=(15, 10))
gs = fig.add_gridspec(8, 10, hspace=3.5, wspace=1.5)
plt.subplots_adjust(left=0.1, bottom=0.05, right=0.9, top=0.95, wspace=0, hspace=0)
ax1=fig.add_subplot(gs[0:4,0:10])
left,bottom,width,height=[0.45,0.83,0.4,0.1]
ax_new=fig.add_axes([left,bottom,width,height])
ax_new.plot(time_trunc1,sst,'b')
ax_new.legend(["detrended plot",],loc="upper right")
ax1.plot(time_trunc1,trend_vel1_pf1,'r')
ax1.set_xlim(xlim[:])
ax1.set_ylim(-1,1)
ax1.set_xlabel('time period from 7:30 UT to 10:30 UT',fontsize=20)
ax1.set_ylabel('Signal',fontsize=20)
ax1.legend(["original signal","trend"],loc='lower right')
ax1.tick_params(axis="x",labelsize=10)
ax1.tick_params(axis="y",labelsize=14)
fig.suptitle("Post-Flare",fontsize=25)

#------contour plot wavelet power spectrum
ax2=fig.add_subplot(gs[4:8,0:4])
levels=[0,0.5,1,2,4,5,6,7,8,10,15,19,28,57,999]
mycmap2=plt.get_cmap('binary')
CS=ax2.contourf(time_trunc1, period_new, power, cmap=mycmap2)
im=ax2.contourf(CS, cmap=mycmap2)
ax2.set_xlabel('time(From 7:30 UT to 10:30 UT)',fontsize=20)
ax2.set_ylabel('Periods(in min)',fontsize=20)
ax2.set_xlim(xlim[:])
ax2.set_title("power spectrum",fontsize=20)
ax2.plot(time_trunc1,[coi[i] for i in range(len(time_trunc1))],'k')
ax2.tick_params(axis="x",labelsize=14)
ax2.tick_params(axis="y",labelsize=14)
ax2.set_ylim([np.min(period_new), np.max(period_new)])
ax2_1 = plt.gca().yaxis
ax2_1.set_major_formatter(ticker.ScalarFormatter())
#ax2.set_ticklabel_format(axis='y',style='plain')

#-------global wavelet
ax3=fig.add_subplot(gs[4:8,4:7])
X_=np.linspace(np.array(period_new).min(),np.array(period_new).max())
Smooth_globalws=interpol(period_new,global_ws,X_)
ax3.plot(Smooth_globalws,X_)
ax3.plot(global_signif, period_new, '--')
ax3.set_xlabel("Power",fontsize=20)
ax3.set_ylabel("periods(min)",fontsize=20)
ax3.set_title("global wavelet spectrum",fontsize=20)
ax3.set_xlim([0,1.25*np.max(Smooth_globalws)])
ax3.tick_params(axis="x",labelsize=14)
ax3.tick_params(axis="y",labelsize=14)
ax3.set_ylim([np.min(period_new), np.max(period_new)])
plt.show()


#-----fft graph
plt.plot()
plt.rcParams['figure.figsize']=(5,5)
sig_fft=fft(sst,norm="forward")
power=np.abs(sig_fft)**2
sample_freq=fftfreq(len(sst),1)
pos_mask=np.where(sample_freq>0)
freqs=sample_freq[pos_mask]
cutoff_freq,cutoff_pwr=freqs[0:110],power[0:110]
peaks,_=find_peaks(cutoff_pwr,height=np.std(cutoff_pwr))
peak_pwr=cutoff_pwr[peaks]
sorted_arr=peak_pwr.argsort()[::-1][0:3]
sorted_peaks=peaks[sorted_arr]
sorted_pwr=cutoff_pwr[sorted_peaks]
sorted_frq=cutoff_freq[sorted_peaks]

sorted_tim=(1.0/sorted_frq)/60.0
print(sorted_tim)
freq_par=[cutoff_freq,cutoff_pwr]
sorted_par=[sorted_tim,sorted_pwr]
period_fft=(1.0/freq_par[0])/60.0
plt.plot(period_fft,freq_par[1],lw=1.5)
plt.plot(sorted_par[0],sorted_par[1],'o',color='r',markersize=14)
#plt.tight_layout()
plt.show()


#-----------fft graph
sig_fft=rfft(sst,norm="forward")
power=np.abs(sig_fft)**2
sample_freq=rfftfreq(len(sst),1)
pos_mask=np.where(sample_freq>0)
freqs=sample_freq[pos_mask]
cutoff_freq,cutoff_pwr=freqs[0:100],power[0:100]
peaks,_=find_peaks(cutoff_pwr,height=np.std(cutoff_pwr))
peak_pwr=cutoff_pwr[peaks]
sorted_arr=peak_pwr.argsort()[::-1][0:3]
sorted_peaks=peaks[sorted_arr]
sorted_pwr=cutoff_pwr[sorted_peaks]
sorted_frq=cutoff_freq[sorted_peaks]

sorted_tim=(1.0/sorted_frq)/60.0
print(sorted_tim)
freq_par=[cutoff_freq,cutoff_pwr]
sorted_par=[sorted_tim,sorted_pwr]
period_fft=(1.0/freq_par[0])/60.0
plt.plot(period_fft,freq_par[1],lw=1.5)
plt.plot(sorted_par[0],sorted_par[1],'o',color='r',markersize=14)
#plt.tight_layout()
plt.show()



plot_time(time1,time2,devent1,mfevent1)





#wavelet Analysis for pre-flare
def final_plot(time_trunc1,vel_sig,vel_dtrend,vel_trend,mag_sig,mag_dtrend,mag_trend):
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(20, 15, hspace=2.5, wspace=1.5)
    plt.subplots_adjust(left=0.1, bottom=0.05, right=0.9, top=0.95, wspace=0, hspace=0)
    ax1=fig.add_subplot(gs[0:6,0:15])
    ay1=ax1.twinx()
    left,bottom,width,height=[0.45,0.83,0.4,0.1]
    ax_new=fig.add_axes([left,bottom,width,height])
    ay_new=ax_new.twinx()
    ax1.plot(time_trunc1, vel_sig, 'r')
    ax_new.plot(time_trunc1,vel_dtrend,'r')
    ax_new.legend(["detrended plot for velocity",],loc="upper right")
    ax1.plot(time_trunc1,vel_trend,'k')
    ay1.plot(time_trunc1,mag_sig,'b')
    ay1.plot(time_trunc1,mag_trend,'k')
    ay_new.plot(time_trunc,mag_dtrend,'b')
    ay_new.legend(["detrended plot for magnetic field",],loc='lower right')

    ax1.set_xlim(xlim[:])
    ax1.set_ylim(-1*500,500)
    ay1.set_ylim()
    ax1.set_xlabel('time period from 7:30 UT to 10:30 UT',fontsize=20)
    ax1.set_ylabel('velocity',fontsize=20)
    ax1.legend(["original signal for velocity","trend"],loc='lower right')
    ay1.legend(['original signal for magnetic field',])
    ax1.tick_params(axis="x",labelsize=14)
    ax1.tick_params(axis="y",labelsize=14)
    ay1.tick_params(axis=y,labelsize=14)
    fig.suptitle("Pre-Flare",fontsize=25)
    
    #------contour plot wavelet power spectrum
    
    # for velocity
    ax2=fig.add_subplot(gs[6:13,0:5])
    levels=[0,0.5,1,2,4,5,6,7,8,10,15,19,28,57,999]
    mycmap2=plt.get_cmap('binary')
    CS=ax2.contourf(time_trunc1, period_new, power, 22)
    im=ax2.contourf(CS, cmap=mycmap2)
    ax2.set_xlabel('time(From 7:30 UT to 10:30 UT)',fontsize=20)
    ax2.set_ylabel('Periods(in min)',fontsize=20)
    ax2.set_xlim(xlim[:])
    ax2.set_title("power spectrum",fontsize=20)
    ax2.plot(time_trunc1,[coi[i] for i in range(len(time_trunc1))],'k')
    ax2.tick_params(axis="x",labelsize=14)
    ax2.tick_params(axis="y",labelsize=14)
    ax2.set_ylim([np.min(period_new), np.max(period_new)])
    ax2_1 = plt.gca().yaxis
    ax2_1.set_major_formatter(ticker.ScalarFormatter())
    #ax2.set_ticklabel_format(axis='y',style='plain')
    
    
    # for magnetic field
    axx2=fig.add_subplot(gs[6:13,0:5])
    levels=[0,0.5,1,2,4,5,6,7,8,10,15,19,28,57,999]
    mycmap2=plt.get_cmap('binary')
    CS=axx2.contourf(time_trunc1, period_new, power, 22)
    im=axx2.contourf(CS, cmap=mycmap2)
    axx2.set_xlabel('time(From 7:30 UT to 10:30 UT)',fontsize=20)
    axx2.set_ylabel('Periods(in min)',fontsize=20)
    axx2.set_xlim(xlim[:])
    axx2.set_title("power spectrum",fontsize=20)
    axx2.plot(time_trunc1,[coi[i] for i in range(len(time_trunc1))],'k')
    axx2.tick_params(axis="x",labelsize=14)
    axx2.tick_params(axis="y",labelsize=14)
    axx2.set_ylim([np.min(period_new), np.max(period_new)])
    axx2_1 = plt.gca().yaxis
    axx2_1.set_major_formatter(ticker.ScalarFormatter())
    #ax2.set_ticklabel_format(axis='y',style='plain')

    #-------global wavelet
    ax3=fig.add_subplot(gs[4:8,4:7])
    X_=np.linspace(np.array(period_new).min(),np.array(period_new).max())
    Smooth_globalws=interpol(period_new,global_ws,X_)
    ax3.plot(Smooth_globalws,X_)
    ax3.plot(global_signif, period_new, '--')
    ax3.set_xlabel("Power",fontsize=20)
    ax3.set_ylabel("periods(min)",fontsize=20)
    ax3.set_title("global wavelet spectrum",fontsize=20)
    ax3.set_xlim([0,1.25*np.max(Smooth_globalws)])
    ax3.tick_params(axis="x",labelsize=14)
    ax3.tick_params(axis="y",labelsize=14)
    ax3.set_ylim([np.min(period_new), np.max(period_new)])
    plt.show()

sst=[]
time_trunc1=[]
normal_data=[]
trend_data=[]
#time_trunc1=[time2[i] for i in range(6000,10667)] #truncking the time before the flare
interpolate_vel_pf1=interpol(time1,devent1,time2)
sst_normal=normalization(interpolate_vel_pf1)
trend_vel1_pf1,score=find_trend(time2,sst_normal,4)
print(score)
dtrend_sst=dtrend(sst_normal,trend_vel1_pf1)
for i in range(len(time2)):
    if(i>6000):
        sst.append(dtrend_sst[i])
        time_trunc1.append(time2[i])
        normal_data.append(sst_normal[i])
        trend_data.append(trend_vel1_pf1[i])
time_trunc1=np.array(time_trunc1)
sst=np.array(sst)
normal_data=np.array(normal_data)
trend_data=np.array(trend_data)
#plt.plot(time_trunc1,dtrend_sst)
#plt.show()
variance=np.std(sst)**2
print("variance",variance)
if 0:
    variance=1.0
    sst=sst/np.std(sst,ddof=1)
n=len(sst)
dt=1
xlim=([6000,10667])#plotting range
pad = 1  # pad the time series with zeroes (recommended)
dj = 0.25  # this will do 4 sub-octaves per octave
s0 = 1.5*dt  # this says start at a scale of 6 months
j1 =9/ dj  # this says do 7 powers-of-two with dj sub-octaves each
lag1 = 0.72  # lag-1 autocorrelation for red noise background
print("lag1 = ", lag1)
mother = 'MORLET'
# Wavelet transform:
wave, period, scale, coi = wavelet(sst, dt, pad, dj, s0, j1, mother)
#print(scale)
#print(len(period))
period_new = [period[i]/60 for i in range(len(period))] 
power = (np.abs(wave)) ** 2  # compute wavelet power spectrum
#print(len(power))

period_final=[]
for i in range(len(period_new)):
    if(period_new[i]<14.0):
        period_final.append(period_new[i])        
power_final=[power[i] for i in range(len(period_final))]
#print(len(period_final))
#print(len(power_final))
global_ws = (np.sum(power, axis=1) / n)  # time_trunc1-average over all time_trunc1s
# Significance levels:
signif = wave_signif(([variance]), dt=dt, sigtest=0, scale=scale,
    lag1=lag1, mother=mother)
sig95 = signif[:, np.newaxis].dot(np.ones(n)[np.newaxis, :])  # expand signif --> (J+1)x(N) array
sig95 = power / sig95  # where ratio > 1, power is significant
sig95_new=[]
#for i in range(35):
    #sig95_new.append(sig95[i])
#print(sig95_new)    
# Global wavelet spectrum & significance levels:
dof = n - scale  # the -scale corrects for padding at edges
global_signif = wave_signif(variance, dt=dt, scale=scale, sigtest=1,
    lag1=lag1, dof=dof, mother=mother)

# Scale-average between El Nino periods of 2--8 years
avg = np.logical_and(scale >= 2, scale < 8)
Cdelta = 0.776  # this is for the MORLET wavelet
scale_avg = scale[:, np.newaxis].dot(np.ones(n)[np.newaxis, :])  # expand scale --> (J+1)x(N) array
scale_avg = power / scale_avg  # [Eqn(24)]
scale_avg = dj * dt / Cdelta * sum(scale_avg[avg, :])  # [Eqn(24)]
scaleavg_signif = wave_signif(variance, dt=dt, scale=scale, sigtest=2,
    lag1=lag1, dof=([2,7.9]), mother=mother)

#------------------------------------------------------ Plotting

fig = plt.figure(figsize=(20, 15))
gs = fig.add_gridspec(8, 10, hspace=2.5, wspace=1.5)
plt.subplots_adjust(left=0.1, bottom=0.05, right=0.9, top=0.95, wspace=0, hspace=0)
ax1=fig.add_subplot(gs[0:4,0:10])
left,bottom,width,height=[0.45,0.83,0.4,0.1]
ax_new=fig.add_axes([left,bottom,width,height])
ax1.plot(time_trunc1, normal_data, 'r')
ax1.plot(time_trunc1,trend_data,'k')
ax_new.plot(time_trunc1,sst,'r')
ax_new.legend(["detrended plot",],loc="upper right")

ax1.set_xlim(xlim[:])
ax1.set_ylim(-1,1)
ax1.set_xlabel('time period from 7:30 UT to 10:30 UT',fontsize=20)
ax1.set_ylabel('Signal',fontsize=20)
ax1.legend(["original signal","trend"],loc='lower right')
ax1.tick_params(axis="x",labelsize=14)
ax1.tick_params(axis="y",labelsize=14)
fig.suptitle("Pre-Flare",fontsize=25)

#------contour plot wavelet power spectrum
ax2=fig.add_subplot(gs[4:8,0:4])
levels=[0,0.5,1,2,4,5,6,7,8,10,15,19,28,57,999]
mycmap2=plt.get_cmap('binary')
CS=ax2.contourf(time_trunc1, period_new, power, 22)
im=ax2.contourf(CS, cmap=mycmap2)
ax2.set_xlabel('time(From 7:30 UT to 10:30 UT)',fontsize=20)
ax2.set_ylabel('Periods(in min)',fontsize=20)
ax2.set_xlim(xlim[:])
ax2.set_title("power spectrum",fontsize=20)
ax2.plot(time_trunc1,[coi[i] for i in range(len(time_trunc1))],'k')
ax2.tick_params(axis="x",labelsize=14)
ax2.tick_params(axis="y",labelsize=14)
ax2.set_ylim([np.min(period_new), np.max(period_new)])
ax2_1 = plt.gca().yaxis
ax2_1.set_major_formatter(ticker.ScalarFormatter())
#ax2.set_ticklabel_format(axis='y',style='plain')

#-------global wavelet
ax3=fig.add_subplot(gs[4:8,4:7])
X_=np.linspace(np.array(period_new).min(),np.array(period_new).max())
Smooth_globalws=interpol(period_new,global_ws,X_)
ax3.plot(Smooth_globalws,X_)
ax3.plot(global_signif, period_new, '--')
ax3.set_xlabel("Power",fontsize=20)
ax3.set_ylabel("periods(min)",fontsize=20)
ax3.set_title("global wavelet spectrum",fontsize=20)
ax3.set_xlim([0,1.25*np.max(Smooth_globalws)])
ax3.tick_params(axis="x",labelsize=14)
ax3.tick_params(axis="y",labelsize=14)
ax3.set_ylim([np.min(period_new), np.max(period_new)])
plt.show()

l = ["073034", "102819"] 
start = l[0]
end = l[-1]
final_list = []
while(start != end):
	tmp = start
	h = (int)(tmp[0:2])
	m = (int)(tmp[2:4])
	s = (int)(tmp[4:6])
	s+=3
	if(s>=60):
		m+=1
		s=s-60
	if(m==60):
		h+=1
		m=0
	tmp = "" + str(h).rjust(2,"0") + str(m).rjust(2,"0") + str(s).rjust(2,"0")
	final_list.append(tmp)
	start = tmp
	#print(tmp)
print(len(final_list))
for i in range(len(final_list)):
    if(final_list[i]=="085649"):
        c=i
print(c)    
new_time=np.linspace(0,10666,3555)
interpolate_vel_pf1=interpol(time1,devent1,new_time)
sst_normal=normalization(interpolate_vel_pf1)
trend_vel1_pf1,score=find_trend(new_time,sst_normal,4)
print(score)
dtrend_sst=dtrend(sst_normal,trend_vel1_pf1)
new_time2=[]
devent_new=[]
for i in range(len(new_time)):
    if(i>1724):
        devent_new.append(dtrend_sst[i])
        new_time2.append(new_time[i])
plt.plot(new_time2,devent_new)
plt.show()
sst=devent_new
plt.rcParams['figure.figsize']=(5,5)
sig_fft=fft(sst)
power=np.abs(sig_fft)**2
sample_freq=fftfreq(len(sst),3)
pos_mask=np.where(sample_freq>0)
freqs=sample_freq[pos_mask]
cutoff_freq,cutoff_pwr=freqs[0:500],power[0:500]
peaks,_=find_peaks(cutoff_pwr,height=np.std(cutoff_pwr))
peak_pwr=cutoff_pwr[peaks]
sorted_arr=peak_pwr.argsort()[::-1][0:3]
sorted_peaks=peaks[sorted_arr]
sorted_pwr=cutoff_pwr[sorted_peaks]
sorted_frq=cutoff_freq[sorted_peaks]
sorted_tim=(1.0/sorted_frq)/60.0
freq_par=[cutoff_freq,cutoff_pwr]
sorted_par=[sorted_tim,sorted_pwr]
period_fft=(1.0/freq_par[0])/60.0
plt.plot(period_fft,freq_par[1],lw=1.5)
plt.plot(sorted_par[0],sorted_par[1],'o',color='r',markersize=14)
#plt.tight_layout()
plt.show()


