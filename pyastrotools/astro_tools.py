
'''
Basic Astronomy functions -
1. deg_to_rad() - Convert degree to radians
2. rad_to_deg() - Convert radians to degrees
3. dec_to_time() - Convert decimal to sexagesimal
4. time_to_dec() - Convert sexagesimal to decimal
5. galactic_to_eq_declination - Convert galactic coordinates into equatorial (declination)
6. galactic_to_eq_ra - Convet galactic coordinates into equatorial (RA)
7. ra_dec_difference - Distance between two RA,Dec coordinates
8. abs_to_app - Convert absolute magnitude to apparent magnitude
9. app_to_abs - Convert apparent magnitude to absolute magnitude

RV calculation functions -
1. rv_magnitude - Calculate RV signal using Semi major axis
2.rv_magnitude_period - Calculate RV signal using Period
3.rv_magnitude_period_uncertainty - Calculate RV signal using Period, and also calculate error bars

Spectral utilities -
1. change_spectral_bin - Change dnu to dlambda or vice versa
2. wav_airtovac - Convert wavelength air to vacuum
3. wav_vactoair - Convert wavelength vacuum to air

Stellar parameter scaling relations -
1.  Mdwarf_teff_from_AbsMag_Rabus2019 -  Calculates Teff based on a cubic polynomial from M_G (absolute Gaia mag) from Rabus 2019
2.  Mdwarf_teff_from_r_Mann2015 - Interpolate the Mann r_from_teff function
3.  Mdwarf_r_from_teff_Mann2015 - Get M-dwarf radius from effective temperature
4.  Mdwarf_r_from_teff_feh_Mann2015 - Get M-dwarf radius from effective temperature and metallicity
5. Mdwarf_r_from_ks_Mann2015 - Calculate the stellar radius from absolute K mag from eqn 4 in Mann 2015
6. Mdwarf_r_from_ks_feh_Mann2015 - 	Calculate the stellar radius from absolute K mag and Fe/H from eqn 5 in Mann 2015
7. Mdwarf_m_from_ks_Mann2015 - Calculate the stellar mass from absolute K mag from eqn 10 in Mann 2015
8. Mdwarf_m_from_ks_Mann2019 - Calculate the stellar mass from absolute K mag from eqn 4 in Mann 2019
9. Mdwarf_m_from_r_Schweitzer2019 - Calculate a stellar mass based on the empirically calibrated sample from Schweitzer 2019 (Eqn 6)
10. Mdwarf_m_from_AbsMag_Delfosse2000 - Calculate the stellar mass from absolute  V, J, H, K magnitues from Delfosse 2000
11. Mdwarf_m_from_AbsMag_Benedict2016 - Calculate the stellar mass from absolute K mag from eqn 11 in Benedict 2016
12. Mdwarf_AbsMag_from_m_Benedict2016 - Calculate absolute K and V mag from stellar mass using Eqn 10 in Benedict 2016.
13. PhotometricMetallicity_Bonfils2005 - Use the photometric relation (Eqn 1) from Bonfils et al. 2005 to calculate metallicity
14. PhotometricMetallicity_JohnsonApps2009 - Use the photometric relation from Johnson and Apps 2009 to calculate metallicity
15. PhotometricMetallicity_SchlaufmanLaughlin2010 - Use Eqn 1 from Schlaufman and Laughlin 2010 to calculate the metallicity for M dwarfs
16. PhotometricMetallicity_Neves2012 - Use Eqn 3 from Neves et al. 2012 to calculate the metallicity for M dwarfs
17. fgk_tess_from_mr_feh - Use M,R to calculate log(g), and then invert the Torres 2010 relation to find  Teff.
18. CalcPmodeNuMax - Calculate the maximum frequency for p-mode oscillations
19. CalcPmodePhotAmp - Calculate the photometric amplitude for P-mode oscillations in a given bandpass
20. CalcPmodeDeltaNuMax -Calculate the P-mode oscillation spacing by scaling the solar DeltaNuMax

Query Functions -
1. _QuerySimbad -  Function to query Simbad for following stellar information RA, Dec, PMRA, PMDec, Parallax Epoch
2. _QueryTIC - Query the TIC catalogue
3. _QueryGaia - Query the GAIA catalogue
4. get_stellar_data_and_mag - 	Function to query Simbad, GAIA and TIC for following stellar information RA, Dec, PMRA, PMDec, Parallax Epoch
5. GetUVW_Membership - Get UVW membership using galpy. Assumes the brightest thing within the 60" is the target star

Exoplanet specific functions -
1. calculate_stellar_luminosity - Calculate Stellar luminosity from Radius and Temperature
2. calculate_insolation_flux - Calculate insolation flux on a planet
3. calculate_semi_major_axis - Calculate semi major axis for planet
4. calculate_surface_gravity - Calculate surface gravity for a given M and R
5. calculate_orbvelocity - Calculate orbital velocity from period, or vice versa.
6. calculate_orbperiod - Calculate orbital period given primary stellar mass and semi major axis
7. calculate_eqtemperature = Calculate equilibrium temperature
8. calculate_TSM - Calculate the transmission spectroscopy metric from Kempton 2018
9. calculate_ESM - Calculate Emission Spectroscopy Metric (ESM) from Kempton 2018 (for JWST)
10. calculate_EclipseDepth - Calculate secondary eclipse depth
11. CalculateSurfaceGravity
12. CalculateScaleHeight - Calcualte planetary scale height
13. CalculateCoreMass_Fortney2007 - Calculate the core mass based on Fortney 2007
13. CalculateCoreMass_Thorngren2016 - Calculate the heavy element content for warm Jupiters from Thorngren 2016
14. CalculateCircTimescales_Jackson2008 - 	Calculate the tidal circularization and inspiral time scales based on Persson et al. 2019 which is based on Jackson et al. 2008
15. CalculateCircTimescales_GoldreichSoter1966 - Calculate the tidal circularization and inspiral time scales based on Goldreich & Soter 1966
16. CalculateMdwarfAge_fromProt_Engle2018 - Use the scaling relations from Engle and Guinan 2018 to convert stellar rotation period to age
17. CalculateMdwarfAge_fromProt_Engle2023 - Use the scaling relations from Engle and Guinan 2023 to convert stellar rotation period to age
18. CalculateHillRadius - Calculate the Hill Radius
19. CalculateTidalLuminosity - Calculate the tidal luminosity using equations from Leconte et al. 2010 (also given in Millholand 2020)
20. mass_100_percent_iron_planet - This is from 100% iron curve of Fortney, Marley and Barnes 2007; solving for logM (base 10) via quadratic formula
21. radius_100_percent_iron_planet - This is from 100% iron curve from Fortney, Marley and Barnes 2007; solving for logR (base 10) via quadratic formula.
22. ConvertMetallicityNumberFractionAndMassFraction - Convert between metallicity number and mass fractions
23. CalculateTidalSpinDownTimescale - Calculate the tidal time spin-down timescale based on Eqn 1 from Guillot 1996
24. CalculateRocheLimit - Calculate Roche limit for a planet based on Eggleton 1983
25. CalculateHZ_Kopparapu2013 - Calculate HZ separation based on Kopparapu 2013


Gaia specific functions
1. GaiaDR3_G_GRVS: G - G_RVS from G - G_RP. Sartoretti+2023 Eqs. 9 (<=1.2) and 10 (>1.2)

'''

import numpy as np
import math, os, re
from scipy import stats
from scipy.interpolate import interp1d, griddata
import warnings
import pandas as pd
import matplotlib.pyplot as plt
from uncertainties.umath import *
from uncertainties import ufloat


import astropy
from astropy.io import fits
from astropy import constants as ac
from astropy import units as u
from astropy.utils.exceptions import AstropyDeprecationWarning
from astroquery.simbad import Simbad
from astropy.coordinates import SkyCoord
from astroquery.mast import Catalogs


c = ac.c.value #[m/s]

CodeDir = os.path.dirname(os.path.abspath(__file__))

Simbad.server = 'simbad.harvard.edu'





def deg_to_rad(d):
	'''
	Input: Angle in degrees
	Output: Angle in radians

	Shubham Kanodia 27th April 2021
	'''

	return d*np.pi/180.

def rad_to_deg(r):
	'''
	Input: Angle in radians
	Output: Angle in degrees

	Shubham Kanodia 27th April 2021
	'''

	return r*180./np.pi

def dec_to_time(d):
	'''
	Decimal to Sexigesimal

	Input: Angle in degrees.
	Output: Angle in degrees,minutes,seconds

	Shubham Kanodia 27th April 2021
	'''
	degrees=math.floor(d)
	minutes=math.floor((d-degrees)*60.)
	seconds=(d-degrees-(minutes/60.))*3600.

	return degrees,minutes,seconds


def time_to_dec(d,m,s):
	'''
	Sexagesimal to Decimal

	Input:
		Degrees, Minutes, Seconds
	Output:
		Decimal angle

	Shubham Kanodia 27th April 2021
	'''

	return d+m/60.+s/3600.




def galactic_to_eq_declination(l,b,l_0,delta_0):
	'''
	Returns declination in degrees

	Shubham Kanodia 27th April 2021
	'''
	a=math.asin(math.cos(b)*math.sin(l-l_0)*math.sin(delta_0)+math.sin(b)*math.cos(delta_0))
	return rad_to_deg(a)




def galactic_to_eq_ra(l,b,delta,l_0,alpha_0):
	'''

	Returns RA in degrees, and hours

	Shubham Kanodia 27th April 2021
	'''

	A=math.cos(b)*math.cos(l-l_0)/math.cos(delta)
	C=math.acos(A)
	D=C+alpha_0

	if D>2*np.pi:
		D=D-2*np.pi


	return rad_to_deg(D),rad_to_deg(D)/15

def ra_dec_difference(delta_1,delta_2,alpha_1,theta):
	'''
	Distance between two RA,Dec coordinates
	All in degrees

	Shubham Kanodia 27th April 2021
	'''

	delta_1=deg_to_rad(delta_1)
	delta_2=deg_to_rad(delta_2)
	alpha_1=deg_to_rad(alpha_1)
	theta=deg_to_rad(theta)

	A=math.acos((math.sin(delta_1)*math.sin(delta_2))+(math.cos(delta_1)*math.cos(delta_2)))+alpha_1

	return rad_to_deg(A)


# H=rad_to_deg(math.acos(((0.866)-(math.sin(deg_to_rad(60.8))*math.sin(deg_to_rad(40.79))))/(math.cos(60.8)*math.cos(40.79))))


def abs_to_app(d,M=5):
	"""
	d is the distance in parsec
	M is the Absolute magnitude
	"""
	return M+2.5*math.log10((d/10)**2)

def app_to_abs(d,m):
	'''
	d is in pc
	m : Apparent magnitude
	'''
	return m-5*np.log10(d)+5

def rv_magnitude(pl_masse, st_mass, pl_orbsmax, pl_orbincl=np.pi/2, pl_orbeccen=0):
	'''
	INPUT:
		pl_masse - Mass of planet in Earth mass
		st_mass - Mass of star in sol mass
		pl_orbsmax - Semi Major Axis in AU
		pl_orbincl - Inclination wrt LOS, radians.
		pl_orbeccen - Eccentricity
	OUTPUT:
		RV in m/s

	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021
	'''
	pl_rvamp = (28.4329 * pl_masse * np.sin(pl_orbincl) / ((ac.M_jup/ac.M_earth).value * np.sqrt(1-pl_orbeccen*pl_orbeccen))) * np.sqrt(1 / (st_mass * pl_orbsmax))

	return pl_rvamp

def rv_magnitude_period(pl_masse, st_mass, pl_orbper, pl_orbincl=np.pi/2, pl_orbeccen=0):
	'''
	INPUT:
		pl_masse - Mass of planet in Earth mass
		st_mass - Mass of star in sol mass
		pl_orbsmax - Semi Major Axis in AU
		pl_orbincl - Inclination wrt LOS, radians.
		pl_orbeccen - Eccentricity
		pl_orbper - Orbital Period in years

	OUTPUT:
		RV in m/s


	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021
	'''
	pl_rvamp = (28.4329 * pl_masse * np.sin(pl_orbincl)/ ((np.sqrt(1-pl_orbeccen*pl_orbeccen)*317.8284065946748))) * (st_mass+(pl_masse*3.0034893488507934e-06))**(-2/3) * pl_orbper**(-1/3)

	return pl_rvamp

def rv_magnitude_period_uncertainty(pl_masse, st_mass, pl_orbper, pl_orbincl=np.pi/2, pl_orbeccen=0.0, pl_masseerr1=0.0, st_masserr1=0.0, pl_orbpererr1=0.0, pl_orbinclerr1=0.0, pl_orbeccenerr1=0.0):
	'''
	INPUT:
		pl_masse - Mass of planet in Earth mass
		st_mass - Mass of star in sol mass
		pl_orbincl - Inclination wrt LOS, radians
		pl_orbeccen - Eccentricity
		pl_orbper - Orbital Period in years
		pl_masserr1 - Uncertainty in planetary mass
		st_masserr1 - Uncertainty in stellar mass
		pl_orbpererr1 - Uncertainty in period
		pl_orbinclerr1 - Uncertainty in inclination angle, radians
		pl_orbeccenerr1 - Uncertainty in eccentricity

	OUTPUT:
		RV in m/s

	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021

	'''

	pl_masse = ufloat(pl_masse , pl_masseerr1)
	st_mass = ufloat(st_mass, st_masserr1)
	pl_orbper = ufloat(pl_orbper, pl_orbpererr1)
	pl_orbincl = ufloat(pl_orbincl, pl_orbinclerr1)
	e = ufloat(pl_orbeccen, pl_orbeccenerr1)

	pl_rvamp = (28.4329 * pl_masse * sin(pl_orbincl)/ ((sqrt(1-e*e)*317.8284065946748))) * (st_mass+(pl_masse *3.0034893488507934e-06))**(-2/3) * pl_orbper**(-1/3)

	return pl_rvamp

def rv_magnitude_period_autograd(mp,ms,P,i=np.pi/2,e=0.0, dmp=0.0, dms=0.0, dP=0.0, di=0.0, de=0.0):
	'''
	Untested

	INPUT:
		mp - Mass of planet in Earth mass
		ms - Mass of star in sol mass
		i - Inclination wrt LOS
		e - Eccentricity
		P - Orbital Period in years

		dmp, dms, dP, di, de - Uncertainties in each term

	OUTPUT:
		RV in m/s

	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021
	'''
	# https://github.com/HIPS/autograd
	import autograd.numpy as np
	from autograd import grad

	partial_mp = grad(rv_magnitude_period,0)(mp, ms, P, i, e)*dmp
	partial_ms = grad(rv_magnitude_period,1)(mp, ms, P, i, e)*dms
	partial_P = grad(rv_magnitude_period,2)(mp, ms, P, i, e)*dP
	partial_i = grad(rv_magnitude_period,3)(mp, ms, P, i, e)*di
	partial_e = grad(rv_magnitude_period,4)(mp, ms, P, i, e)*de

	dK = np.sqrt(partial_mp**2 + partial_ms**2 + partial_P**2 + partial_i**2 + partial_e**2)

	return dK


def change_spectral_bin(wavelength=None, nu=None, dnu=None, dlambda = None):
	'''
	Take dnu and wavelength to give dlambda
	INPUT:
		dnu : Width in frequency space[Hz]
		dlambda:
		wavelength: [m]
		nu : [Hz]

	OUTPUT:
		wavelength, dlambda, nu, dnu

	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021

	'''

	if nu:
		wavelength = ac.c/nu
	else:
		nu = ac.c/wavelength

	if dnu:
		dlambda = dnu*wavelength*wavelength/ac.c
	elif dlambda:
		dnu = ac.c*dlambda/(wavelength**2)

	return {'lambda':wavelength.to(u.m),'dlambda':dlambda.to(u.m),'nu':nu.to(u.Hz),'dnu':dnu.to(u.Hz)}



def _QuerySimbad(Name, ReturnAll=False):
    '''
    Query SIMBAD (astroquery >= 0.4.8) for stellar information:
    RA, Dec, PMRA, PMDec, parallax, RV, epoch, spectral type and UBVRIJHK magnitudes.

    INPUTS:
        Name = Name of source. Example: 'GJ 699'
        ReturnAll = If True, also return the full astropy Table from SIMBAD

    OUTPUTS:
        star = dict with ra, dec (deg, ICRS), pmra, pmdec (mas/yr), px (mas), rv (m/s),
               epoch (JD, J2000), sp_type and Umag ... Kmag.
               Values missing in SIMBAD are returned as np.nan ('' for sp_type).
        warning = list of warning strings
        obj = astropy Table returned by SIMBAD (only if ReturnAll=True)
    '''
    warning = []

    print('Querying SIMBAD for {}'.format(Name))

    customSimbad = Simbad()
    customSimbad.server = 'simbad.harvard.edu'
    customSimbad.add_votable_fields('pmra', 'pmdec', 'parallax', 'rvz_radvel', 'sp_type',
                                    'U', 'B', 'V', 'R', 'I', 'J', 'H', 'K', 'ids')

    obj = customSimbad.query_object(Name)
    if obj is None or len(obj) == 0:
        raise ValueError('ERROR: {} target not found. Check target name or enter RA,Dec,PMRA,PMDec,Plx,RV,Epoch manually\n\n'.format(Name))
    warning += ['{} queried from SIMBAD.'.format(Name)]

    def _get(col, missing=np.nan):
        '''First-row value of a column, or `missing` if SIMBAD has no value.'''
        v = obj[col][0]
        return missing if np.ma.is_masked(v) else v

    # Columns are lowercase now, except the filter names (U, B, V, ...)
    cols = ['ra', 'dec', 'pmra', 'pmdec', 'plx_value', 'rvz_radvel', 'sp_type',
            'U', 'B', 'V', 'R', 'I', 'J', 'H', 'K']
    masked = [c for c in cols if np.ma.is_masked(obj[c][0])]
    if masked:
        warning += ['Masked values present in output: {}'.format(', '.join(masked))]

    rv = _get('rvz_radvel')
    star = {'ra': float(_get('ra')),            # deg, ICRS (no conversion needed any more)
            'dec': float(_get('dec')),
            'pmra': float(_get('pmra')),         # mas/yr
            'pmdec': float(_get('pmdec')),
            'px': float(_get('plx_value')),      # mas
            'rv': float(rv) * 1000,              # SIMBAD gives km/s; converting to m/s
            'epoch': 2451545.0,                  # SIMBAD coordinates are at epoch J2000
            'sp_type': str(_get('sp_type', missing='')),
            'Umag': float(_get('U')), 'Bmag': float(_get('B')), 'Vmag': float(_get('V')),
            'Rmag': float(_get('R')), 'Imag': float(_get('I')), 'Jmag': float(_get('J')),
            'Hmag': float(_get('H')), 'Kmag': float(_get('K'))}

    if ReturnAll:
        return star, warning, obj
    else:
        return star, warning

def _QueryTIC(Name):
	"""
	Query the TIC Catalogue

	Name: TIC ID to query TIC catalogue. '172370679'
	Radius: Radius in arcseconds to query
	"""
	TICIdentifier = int(re.sub(r'\D', '', Name))
	_d = Catalogs.query_criteria(catalog="TIC", ID=TICIdentifier).to_pandas()

	return _d


def _QueryGaia(coord, Radius=20):
	"""
	Query Gaia catalogue
	coord: Astropy SkyCoord object
	Radius: Radius in arcseconds to query
	"""
	from astroquery.gaia import Gaia

	j = Gaia.cone_search_async(coord, Radius*u.arcsec)
	r = j.get_results()

	return r



def get_stellar_data_and_mag(name='',
					RA=None, Dec=None, PMRA=None, PMDec=None,PMEpoch = 2015.5, Plx=None, Equinox=2000.0, Vmag=None, Jmag=None,
					QueryTIC=True, QueryGaia=True, QuerySimbad=True):
	'''
	Function to query Simbad, GAIA and TIC for following stellar information RA, Dec, PMRA, PMDec, Parallax Epoch
	INPUTS:
		name = Name of source. Example

	from pyastrotools.astro_tools
	Shubham Kanodia 24th February 2022

	'''
	warning = []

	star_input = {'ra':RA,'dec':Dec,'pmra':PMRA,'pmdec':PMDec,'PMEpoch':PMEpoch, 'px':Plx, 'Equinox':Equinox, 'Vmag': Vmag, 'Jmag':Jmag, 'rv':None, 'sp_type':None,
	'Umag':None,'Bmag':None, 'Vmag':None,'Rmag':None,'Imag':None,'Jmag':None, 'Hmag':None,'Kmag':None}

	star_simbad = {}
	star_tic = {}

	if QuerySimbad:
		star, warning = _QuerySimbad(name)

		star_simbad = star.copy()
	if QueryTIC:
		print('Querying TIC for {}'.format(name))
		_d = _QueryTIC(name)
		if len(_d)==0:
			print("Nothing found in TIC for {}".format(name))
		else:
			star_tic['ra'] = _d.ra[0]
			star_tic['dec'] = _d.dec[0]
			star_tic['pmra'] = _d['pmRA'][0]
			star_tic['pmdec'] = _d['pmDEC'][0]
			star_tic['Umag'] = _d['umag'][0]
			star_tic['Bmag'] = _d['Bmag'][0]
			star_tic['Vmag'] = _d['Vmag'][0]
			star_tic['Rmag'] = _d['rmag'][0]
			star_tic['Imag'] = _d['imag'][0]
			star_tic['Jmag'] = _d['Jmag'][0]
			star_tic['Hmag'] = _d['Hmag'][0]
			star_tic['Kmag'] = _d['Kmag'][0]
			star_tic['px'] = _d['plx'][0]

		star_output = star_tic.copy()
	else:
		star_output = star_input.copy()
	star_output.update({k:star_simbad[k] for k in star_output if star_output[k] is None})
	star_output.update({k:star_input[k] for k in star_input if star_input[k] is not None})

	coord = SkyCoord(ra=star_output['ra'], dec=star_output['dec'], unit=(u.degree, u.degree), frame='icrs')


	if QueryGaia:
		from astroquery.gaia import Gaia

		r = _QueryGaia(coord, Radius=50)
		star_output['pmra'] = r['pmra'][0]
		star_output['pmdec'] = r['pmdec'][0]
		print('Querying GAIA for {}'.format(name))

	# Fill Masked values with None. Again.
	for i in [k for k in star_output if star_output[k]==1e20]:
		star_output[i]=star_output

	return star_output

def wav_airtovac(la):
	""" Converts air wavelength (Angstoms) to vaccum wavelength (Angstoms).
	Input should be in Angstoms.
	Using the equation 3 in IAU standard accorind to Morton 1991
	http://adsabs.harvard.edu/abs/1991ApJS...77..119M

	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021

	"""
	sig = 1e4/la
	# n - 1 =
	n_m_1 = 6.4328e-5 + 2.94981e-2/(146-sig**2) + 2.5540e-4/(41-sig**2)
	lv = la + la*n_m_1
	return lv

def wav_vactoair(lv):
	""" Converts vaccum wavelength (Angstoms) to air wavelength (Angstoms).
	Input should be in Angstoms.
	Using the equation 3 in IAU standard accorind to Morton 1991
	http://adsabs.harvard.edu/abs/1991ApJS...77..119M

	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021

	"""
	sig = 1e4/lv
	# n - 1 =
	n_m_1 = 6.4328e-5 + 2.94981e-2/(146-sig**2) + 2.5540e-4/(41-sig**2)
	la = lv/(1 + n_m_1)
	return la


def Mdwarf_teff_from_AbsMag_Rabus2019(MG):
	"""
	Calculates Teff based on a cubic polynomial from M_G (absolute Gaia mag) from Rabus 2019
	"""
	Teff = ufloat(10171.7, 1449.6) - ufloat(1493.4, 410.8)*MG + ufloat(114.1, 38.3)*(MG**2) - ufloat(3.2, 1.2)*(MG**3)

	return Teff


def Mdwarf_teff_from_r_Mann2015(st_rad,plot=False):
	"""
	 Interpolate the Mann r_from_teff function

	INPUT:
		radius in solar radii

	OUTPUT:
		Teff in K

	NOTES:
		only valid for 0.125 R_sun and 0.68 R_sun. If not, will return nan

	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021

	"""
	m = (st_rad>0.125)&(st_rad<0.68)
	if np.sum(~m)>0:
		print('Using {} elements and {} are nans'.format(np.sum(m),np.sum(~m)))

	_T = np.linspace(2700,4200) # Mann sample
	_R = Mdwarf_r_from_teff_Mann2015(_T)
	teffs = np.ones(np.size(st_rad))*np.nan
	teffs[m] = interp1d(_R,_T,kind='linear')(st_rad[m])
	if plot:
		fig, ax = plt.subplots()
		ax.plot(teffs,st_rad,'k.')
	return teffs

def Mdwarf_r_from_teff_Mann2015(st_teff,plot=False):
	"""
	Get M-dwarf radius from effective temperature

	INPUT:
		effective temperature in K. Has to be between 2700K and 4200K

	OUTPUT:
		stellar radius in solar radii
		is between 0.125 R_sun and 0.68 R_sun

	NOTES:
		Figure 9 in Mann et al. 2015
		Equation 4
		Constants in Table 1

	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021

	"""
	# if np.any(st_teff>4200):
		# print("Warning {} elements with TEFF>4200K".format(np.sum(st_teff>4200)))
	# if np.any(st_teff>2700):
		# print("Warning {} elements with TEFF<2700K".format(np.sum(st_teff<2700)))
	a = 10.5440
	b = -33.7546
	c = 35.1909
	d = -11.59280
	X = st_teff/3500.
	R = a + b*X + c*X**2. + d*X**3.
	if plot:
		fig, ax = plt.subplots()
		_T = np.linspace(2700,4200) # Mann sample
		_X = _T/3500.
		_R = a + b*_X + c*_X**2. + d*_X**3.
		ax.plot(st_teff,R,'k.')
		ax.plot(_T,_R,color='red')
	return R


def Mdwarf_r_from_teff_feh_Mann2015(st_teff, FeH=None):
	"""
	Get M-dwarf radius from effective temperature and metallicity

	INPUT:
		Effective temperature in K. Has to be between 2700K and 4200K

	OUTPUT:
		stellar radius in solar radii
		is between 0.125 R_sun and 0.68 R_sun

	NOTES:
		Figure 9 in Mann et al. 2015
		Equation 5
		Constants in Table 1

	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021

	"""

	if FeH is None:
		return Mdwarf_r_from_teff_Mann2015(st_teff)
	# if np.any(st_teff>4200):
		# print("Warning {} elements with TEFF>4200K".format(np.sum(st_teff>4200)))
	# if np.any(st_teff>2700):
		# print("Warning {} elements with TEFF<2700K".format(np.sum(st_teff<2700)))
	a = 16.7700
	b = -54.3210
	c = 57.6627
	d = -19.6994
	f = 0.4565
	X = st_teff/3500.
	R = (a + b*X + c*X**2. + d*X**3.) * (1 + f*FeH)

	return R



def Mdwarf_r_from_ks_Mann2015(AbsK):
	"""
	Calculate the stellar radius from absolute K mag from eqn 4 in Mann 2015
	Typical scatter in radius is ~20%
	"""

	a = 1.9515
	b = -0.3520
	c = 0.01680

	radius = a + b*AbsK + c*(AbsK**2)

	return radius

def Mdwarf_r_from_ks_feh_Mann2015(AbsK, FeH=None):
	"""
	Calculate the stellar radius from absolute K mag from eqn 5 in Mann 2015
	Typical scatter in radius is ~20%
	"""

	if FeH is None:
		return Mdwarf_r_from_ks_Mann2015(AbsK)

	a = 1.9305
	b = -0.3466
	c = 0.01647
	f = 0.04458

	radius = (a + b*AbsK + c*(AbsK**2))* (1 + f*FeH)

	return radius

def Mdwarf_m_from_ks_Mann2015(AbsK):
	"""
	Calculate the stellar mass from absolute K mag from eqn 10 in Mann 2015
	Typical scatter in mass is ~??%
	"""

	a = 0.5858
	b = 0.3872
	c = - 0.1217
	d = 0.0106
	e = -2.7262 * 1e-4

	mass = a + b*AbsK + c*(AbsK**2) + d*(AbsK**3)+ e*(AbsK**4)
	return mass

def Mdwarf_m_from_ks_Mann2019(AbsK):
	"""
	Calculate the stellar mass from absolute K mag from eqn 4 in Mann 2019
	Typical scatter in mass is 2-3%
	"""
	a = [-0.642, -0.208, -8.43e-4, 7.87e-3, 1.42e-4, -2.13e-4]
	zp = 7.5
	M = 0

	for i in range(len(a)): M+=a[i]*((AbsK - zp)**i)

	return 10**M


def Mdwarf_m_from_r_Schweitzer2019(radius):
	"""
	Calculate a stellar mass based on the empirically calibrated sample from Schweitzer 2019 (Eqn 6)
	"""

	a = ufloat(-0.0240, 0.0076)
	b = ufloat(1.055, 0.017)

	return a + b*radius


def Mdwarf_m_from_AbsMag_Delfosse2000(AbsK=None, AbsH=None, AbsJ=None, AbsV=None):
	"""
	Calculate the stellar mass from absolute  V, J, H, K magnitues from Delfosse 2000

	Check if the magnitudes fall within the range of the paper, i.e. roughly 0.1 to 0.5 M_sun

	Output:
		AbsK, AbsH, AbsJ, AbsV
	"""
	if AbsK is not None:
		CoeffK = [1.8, 6.12, 13.205, -6.2315, 0.37529]
		StMass_K = 0
		for i in range(len(CoeffK)): StMass_K += (AbsK**i) * CoeffK[i]
		StMass_K = 10**(StMass_K*1e-3)
	else: StMass_K = None

	if AbsH is not None:
		CoeffH = [1.4, 4.76, 10.641, -5.0320, 0.28396]
		StMass_H = 0
		for i in range(len(CoeffH)): StMass_H += (AbsH**i) * CoeffH[i]
		StMass_H = 10**(StMass_H*1e-3)
	else: StMass_H = None

	if AbsJ is not None:
		CoeffJ = [1.6, 6.01, 14.888, -5.3557, 0.28396]
		StMass_J = 0
		for i in range(len(CoeffJ)): StMass_J += (AbsJ**i) * CoeffJ[i]
		StMass_J = 10**(StMass_J*1e-3)
	else: StMass_J = None

	if AbsV is not None:
		CoeffV = [0.3, 1.87, 7.6140, -1.6980, 0.060958]
		StMass_V = 0
		for i in range(len(CoeffV)): StMass_V += (AbsV**i) * CoeffV[i]
		StMass_V = 10**(StMass_J*1e-3)
	else: StMass_V = None

	return StMass_K, StMass_H, StMass_J, StMass_V

def Mdwarf_m_from_AbsMag_Benedict2016(AbsK=None, AbsV=None):
	"""
	Calculate the stellar mass from absolute K mag from eqn 11 in Benedict 2016
	Typical scatter in mass is 2-3%
	"""
	if AbsK is not None:
		C0 = ufloat(0.2311, 0.0004)
		C1 = ufloat(-0.1352, 0.0007)
		C2 = ufloat(0.0400, 0.0005)
		C3 = ufloat(0.0038, 0.0002)
		C4 = ufloat(-0.0032, 0.0001)
		x0 = 7.5

		StMass_K = C0 + C1*(AbsK - x0) + C2*((AbsK - x0)**2)  + C3*((AbsK - x0)**3)  + C4*((AbsK - x0)**4)
	else: StMass_K = None

	if AbsV is not None:
		C0 = ufloat(0.19226, 0.000424)
		C1 = ufloat(-0.050737, 0.000582)
		C2 = ufloat(0.01037, 0.00021)
		C3 = ufloat(-0.00075399, 4.57e-5)
		C4 = ufloat(1.9858e-5, 1.09e-5)
		x0 = 13

		StMass_V = C0 + C1*(AbsV - x0) + C2*((AbsV - x0)**2)  + C3*((AbsV - x0)**3)  + C4*((AbsV - x0)**4)
	else: StMass_V = None

	return StMass_K, StMass_V

def Mdwarf_AbsMag_from_m_Benedict2016(StMass):
	"""
	Calculate absolute K and V mag from stellar mass using Eqn 10 in Benedict 2016.

	Typical errors:
		Vmag : 0.19 mag
		Kmag: 0.09 mag

	"""

	y0 = -11.41;
	A1 = 1.64; Tau1 = 0.05;
	A2 = 19.81; Tau2 = 3.1
	x0 = 0.076
	AbsK = y0 + A1*np.exp( - (StMass - x0)/Tau1) + A2*np.exp( - (StMass - x0)/Tau2)

	y0 = -2.59;
	A1 = 4.77; Tau1 = 0.03;
	A2 = 16.98; Tau2 = 1.38;
	x0 = 0.076
	AbsV = y0 + A1*np.exp( - (StMass - x0)/Tau1) + A2*np.exp( - (StMass - x0)/Tau2)

	return AbsK, AbsV


def PhotometricMetallicity_Bonfils2005(V, K, MK):
	"""
	Use Eqn 1 from Bonfils et al. 2005 to calculate the metallicity for M dwarfs

	INPUTS:
		V: V mag (apparent)
		K: K mag (apparent)
		MK: Absolute K mag
	OUTPUTS:
		Fe/H: Metallicity

	from pyastrotools.astro_tools
	Shubham Kanodia 24th Jan 2022
	"""

	FeH = 0.196 - 1.527*MK + 0.091*(MK**2) + 1.886*(V-K) - 0.142*((V-K)**2)

	return FeH


def PhotometricMetallicity_JohnsonApps2009(V, K, MK):
	"""
	Use Eqn 1 from Johnson and Apps et al. 2009 to calculate the metallicity for M dwarfs

	INPUTS:
		V: V mag (apparent)
		K: K mag (apparent)
		MK: Absolute K mag
	OUTPUTS:
		Fe/H: Metallicity

	from pyastrotools.astro_tools
	Shubham Kanodia 24th Jan 2022

	"""

	x = (V-K)
	# Coefficients from Section 2 of the paper
	Coeff = [-9.58933, 17.3952,-8.88365, 2.22598, -0.258854, 0.0113399]
	IsoMetallicityContour = 0
	for i in range(len(Coeff)): IsoMetallicityContour+= ((x**i)*Coeff[i])

	FeH = 0.56 * (IsoMetallicityContour-MK) - 0.05

	return FeH


def PhotometricMetallicity_SchlaufmanLaughlin2010(V, K, MK):
	"""
	Use Eqn 1 from Schlaufman and Laughlin 2010 to calculate the metallicity for M dwarfs

	INPUTS:
		V: V mag (apparent)
		K: K mag (apparent)
		MK: Absolute K mag
	OUTPUTS:
		Fe/H: Metallicity

	from pyastrotools.astro_tools
	Shubham Kanodia 24th Jan 2022
	"""

	x = MK
	# Coefficients from Section 2 of the paper
	Coeff = [51.1413, -39.3756, 12.2862, -1.83916, 0.134266, -0.00382023]
	V_K_Iso = 0
	for i in range(len(Coeff)): V_K_Iso+= ((x**i)*Coeff[i])

	Delta = V - K - V_K_Iso

	FeH = 0.79 * Delta - 0.17

	return FeH


def PhotometricMetallicity_Neves2012(V, K, MK):
	"""
	Use Eqn 1 from Neves et al. 2010 to calculate the metallicity for M dwarfs

	INPUTS:
		V: V mag (apparent)
		K: K mag (apparent)
		MK: Absolute K mag
	OUTPUTS:
		Fe/H: Metallicity

	from pyastrotools.astro_tools
	Shubham Kanodia 24th Jan 2022
	"""

	x = MK
	# Coefficients from Section 2 of the paper
	Coeff = [51.1413, -39.3756, 12.2862, -1.83916, 0.134266, -0.00382023]
	V_K_Iso = 0
	for i in range(len(Coeff)): V_K_Iso+= ((x**i)*Coeff[i])

	Delta = V - K - V_K_Iso

	FeH = 0.57 * Delta - 0.17

	return FeH


def fgk_teff_from_mr_feh(st_mass, st_rad, FeH=0):
	"""
	Calculate Teff from Stellar Mass, Radius and Fe/H.
	Use M,R to calculate log(g), and then invert the Torres 2010 relation to find
	Teff.

	CAUTION: Approximate, check for precise applications.
	http://adsabs.harvard.edu/abs/2010A%26ARv..18...67T

	INPUTS:
		st_mass - Mass of the star in solar mass
		st_rad - Radius of the star in solar radii
		FeH - Stellar Metallicity
	OUTPUTS:
		teff - Effective temperature of the star in Kelvins

	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021

	"""
	g = (ac.G*(st_mass * ac.M_sun)/((st_rad * ac.R_sun)**2)).to(u.cm/(u.s)**2)
	logg = np.log10(g.value)

	ai = [1.5689,1.3787,0.4243,1.139,-0.14250,0.01969,0.10100]
	bi = [2.4427,0.6679,0.1771,0.705,-0.21415,0.02306,0.04173]


	logM = np.log10(st_mass)
	logR = np.log10(st_rad)

	Mass_LHS = logM - ai[6]*FeH - ai[5]*(logg)**3 - ai[4]*(logg)**2 - ai[0]
	Radius_LHS = logR - bi[6]*FeH - bi[5]*(logg)**3 - bi[4]*(logg)**2 - bi[0]

	x_m = np.roots([ai[3], ai[2], ai[1], -Mass_LHS])
	T_m = 10 ** (x_m[np.isreal(x_m)].real + 4.1)

	x_r = np.roots([bi[3], bi[2], bi[1], -Radius_LHS])
	T_r = 10 ** (x_r[np.isreal(x_r)].real + 4.1)

	teff = T_m/2. + T_r/2.

	return teff

def calculate_stellar_luminosity(st_rad, st_teff, st_raderr1=0.0, st_tefferr1=0.0):
	"""
	Calculate the Stellar luminosity relative to solar luminosity.
	INPUT:
		st_rad: Radius of the star in units of solar radii
		Teff: Effective temperature of star in Kelvin. Assuming Teff_sol = 5777K
		Uncertainties in st_rad, Teff
	OUTPUT:
		L_star: In units of L_sol

	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021
	"""

	st_rad = ufloat(st_rad, st_raderr1)
	Teff = ufloat(st_teff, st_tefferr1)

	Teff_sol = 5777

	return (st_rad)**2 * (Teff/Teff_sol)**4


def calculate_insolation_flux(st_lum, pl_orbsmax, st_lumerr1=0.0, pl_orbsmaxerr1=0.0):
	"""
	Calculate the insolation flux incident on a planet.
	INPUT:
		st_lum: Luminosity of the star in units of L_sol
		semi_major_axis: Semi major axis in AU
	OUTPUT:
		S: Insolation flux in units of S_earth

	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021

	"""

	st_lum = ufloat(st_lum, st_lumerr1)
	pl_orbsmax = ufloat(pl_orbsmax, pl_orbsmaxerr1)

	return st_lum * (1/pl_orbsmax)**2


def calculate_semi_major_axis(st_mass, pl_orbper, st_masserr1=0.0, pl_orbpererr1=0.0):
	"""
	Calculate the Semi Major Axis given the orbital period and the stellar mass.
	INPUTS:
		st_mass = Stellar Mass in Solar Masses
		st_masserr1 = Error
		pl_orbper = Orbital Period in years
		pl_orbpererr1 = Error
	OUTPUTS:
		pl_orbsmax = In AU

	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021

	"""

	pl_orbper = (pl_orbper*u.yr).to(u.s).value
	pl_orbpererr1 = (pl_orbpererr1*u.yr).to(u.s).value
	pl_orbper = ufloat(pl_orbper, pl_orbpererr1)
	st_mass = (st_mass*ac.M_sun).to(u.kg).value
	st_masserr1 = (st_masserr1*ac.M_sun).to(u.kg).value
	st_mass = ufloat(st_mass, st_masserr1)

	AU = (ac.au).to(u.m).value

	pl_orbsmax = (((pl_orbper**2) * (ac.G.value*st_mass))/(4*np.pi**2))**(1/3) / AU

	return pl_orbsmax

def calculate_surface_gravity(pl_rade, pl_masse, pl_radeerr1=None, pl_masseerr1=None):
	'''
	Calculate the surface gravity for a planet in m/s2

	INPUTS:
		pl_masse = Planetary mass in Earth masses
		pl_rade = Planetary radius in Earth radii


	'''
	if pl_radeerr1 is None: pl_radeerr1 = 0
	Radius = ufloat(pl_rade, pl_radeerr1)
	if pl_masseerr1 is None: pl_masseerr1 = 0
	Mass = ufloat(pl_masse, pl_masseerr1)

	Gravity = (ac.G * (Mass*ac.M_earth) / ((Radius*ac.R_earth)**2)) # Where the surface gravity for Earth is 9.79 m/s2

	return Gravity


def calculate_orbvelocity(st_mass, pl_orbper=None, pl_orbsmax=None):
	"""
	Calculate orbital period (years), semi-major axis (AU) and orbital velocity for planet
	INPUTS:
		st_mass = Stellar Mass in solar masses
		pl_orbper = Orbital period in years
		pl_obrsmax = Semi Major axis in AU
			Need either period or semi major axis

	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021

	"""
	st_mass = (st_mass*ac.M_sun).to(u.M_sun)

	if pl_orbper is not None:
		pl_orbper = (pl_orbper*u.yr)
		pl_orbsmax = calculate_semi_major_axis(st_mass=st_mass.to(u.M_sun).value, pl_orbper=pl_orbper.value).n * u.au

	elif pl_orbsmax is not None:
		pl_orbsmax = (pl_orbsmax)*u.au
		pl_orbper = calculate_orbperiod(st_mass.value, pl_orbsmax.value) * u.yr

	pl_orbvel = np.sqrt(ac.G*st_mass/(pl_orbsmax)).to(u.km/u.s)

	return pl_orbper, pl_orbsmax, pl_orbvel




def calculate_orbperiod(st_mass, pl_orbsmax, secondary_mass=0):
	"""
	Calculate the orbital period given the Semi Major Axis and the stellar mass.
	INPUTS:
		st_mass = Stellar Mass in Solar Masses
		pl_orbsmax = In AU

		Optional:  secondary_mass: Mass of the secondary in Solar Masses

	OUTPUTS:
		pl_orbper = Orbital Period in years

	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021

	"""
	pl_orbsmax = (pl_orbsmax*ac.au).to(u.m)
	# ~ pl_orbper = (pl_orbper*u.yr).to(u.s)
	st_mass = (st_mass*ac.M_sun).to(u.kg)
	secondary_mass = (secondary_mass*ac.M_sun).to(u.kg)

	pl_orbper = (((pl_orbsmax**3) * (4*np.pi**2)/(ac.G*(st_mass+secondary_mass))))**(1/2)

	return pl_orbper.to(u.yr).value

def calculate_eqtemperature(st_rad, st_teff, pl_orbsmax, st_raderr1=0.0, st_tefferr1=0.0, pl_orbsmaxerr1=0.0):
	"""
	Calculate the equilibrium temperature for planets.
	INPUTS:
		st_rad = Stellar Radius in Sol radi
		st_teff = Effective Temperature in Kelvin
		pl_orbsmax = Semi major axis in AU
	OUTPUTS:
		pl_eqt =


	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021
	"""
	AU2SolarRadii = u.AU.to(u.R_sun)

	st_rad = ufloat(st_rad, st_raderr1)
	st_teff = ufloat(st_teff, st_tefferr1)
	pl_orbsmax = ufloat(pl_orbsmax*AU2SolarRadii, pl_orbsmaxerr1*AU2SolarRadii)


	return st_teff * ((st_rad/pl_orbsmax/2)**(1/2))



def calculate_semimajoraxis_from_eqtemperature(st_rad, st_teff, pl_eqt, st_raderr1=0.0, st_tefferr1=0.0, pl_eqterr1=0.0):
	"""
	Calculate the semi-major axis of the planet from its  equilibrium temperature
	INPUTS:
		st_rad = Stellar Radius in Sol radi
		st_teff = Effective Temperature in Kelvin
		pl_eqt = Equilibrium Temperature (Kelvin)
	OUTPUTS:
		pl_orbsmax  =  Semi major axis in AU

	from pyastrotools.astro_tools
	Shubham Kanodia 17th July 2025
	"""

	AU2SolarRadii = u.AU.to(u.R_sun)

	st_rad = ufloat(st_rad, st_raderr1)
	st_teff = ufloat(st_teff, st_tefferr1)
	pl_eqt = ufloat(pl_eqt, pl_eqterr1)

	pl_orbsmax =  ((st_teff/pl_eqt)**2) / AU2SolarRadii/2

	return pl_orbsmax


def calculate_semimajoraxis_from_eqtemperature_stlum(st_lum, pl_eqt):
	"""
	Calculate the semi-major axis of the planet from its  equilibrium temperature
	INPUTS:
		st_lum = Stellar Luminosity (x Solar Luminosity)
		pl_eqt = Equilibrium Temperature (Kelvin)
	OUTPUTS:
		pl_orbsmax  =  Semi major axis in AU

	from pyastrotools.astro_tools
	Shubham Kanodia 6th May 2026
	"""

	pl_orbsmax =  np.sqrt(st_lum*u.L_sun / (16*np.pi*ac.sigma_sb * ((pl_eqt*u.K)**4)))

	return pl_orbsmax.to(u.au)

def calculate_eqtemperature_frominsolation(pl_insol):
	"""
	Calculate the equilibrium temperature from insolation flux
	INPUTS:
		pl_insol = Insolation flux in units of S_earth
	OUTPUTS:
		pl_eqt = EqT of the planet in Kelvin


	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021
	"""

	return 278.57*pl_insol**(0.25)


def calculate_TSM(pl_rade, pl_eqt, pl_masse, st_rad, st_j, pl_radeerr1=0.0, pl_eqterr1=0.0, pl_masseerr1=0.0, st_raderr1=0.0):
	"""
	Calculate Transmission Spectroscopy Metric (TSM) from Kempton 2018 (for JWST)
	INPUTS:
		pl_rade = Planetary radius in Earth radii
		pl_eqt = Equilibrium Temperature in Kelvin
		pl_masse = Planetary mass in Earth masses
		st_rad = Stellar Radius in Sol radi
		st_j = J magnitude
	OUTPUTS:
		TSM

	from pyastrotools.astro_tools
	Shubham Kanodia 27th April 2021

	"""

	if pl_rade < 1.5:
		scale = 0.19
	elif pl_rade < 2.75:
		scale = 1.26
	elif pl_rade < 4.0:
		scale = 1.28
	else:
		scale = 1.15

	pl_rade = ufloat(pl_rade, pl_radeerr1)
	pl_eqt = ufloat(pl_eqt, pl_eqterr1)
	pl_masse = ufloat(pl_masse, pl_masseerr1)
	st_rad = ufloat(st_rad, st_raderr1)

	TSM = scale * (((pl_rade**3)*pl_eqt)/(pl_masse*st_rad*st_rad)) * 10**(-st_j/5)

	return TSM

def calculate_ESM(pl_rade, pl_eqt, st_rad, st_teff, st_k, consider_wl=7.5, pl_radeerr1=0.0, st_raderr1=0.0):
	"""
	Calculate Emission Spectroscopy Metric (ESM) from Kempton 2018 (for JWST)
	INPUTS:
		pl_rade = Planetary radius in Earth radii
		pl_eqt = Equilibrium Temperature in Kelvin
		st_rad = Stellar Radius in Sol radi
		st_teff = Effective Temperature in Kelvin
		st_k = K magnitude
		consider_wl = Wavelength (in um) at which the blackbody is calculated
	OUTPUTS:
		ESM

	from pyastrotools.astro_tools
	Shubham Kanodia 23rd August 2022

	"""

	from astropy.modeling import models

	Rsun2Rearth = u.R_sun.to(u.R_earth)

	pl_rade = ufloat(pl_rade, pl_radeerr1)
	st_rad = ufloat(st_rad, st_raderr1)

	ESM = (4.29e6)*((pl_rade/st_rad/Rsun2Rearth)**2) * (models.BlackBody(temperature=pl_eqt*1.10*u.K)(consider_wl*u.um) / models.BlackBody(temperature=st_teff*u.K)(consider_wl*u.um)).value *  (10**(-st_k/5))

	return ESM


"""
from pyastrotools.astro_tools import calculate_EclipseDepth
import numpy as np

wl = np.arange(0.6, 15.5, 0.1)
pl_rade = 13.2
pl_eqt = 593
st_rad = 0.351
st_teff = 3363

depth = calculate_EclipseDepth(wl, pl_rade, pl_eqt, st_rad, st_teff)
"""

def calculate_EclipseDepth(wl, pl_rade, pl_eqt, st_rad, st_teff):
	"""
	Calculate Eclipse Depth
	INPUTS:
		wl = Wavelength in um
		pl_rade = Planetary radius in Earth radii
		pl_eqt = Equilibrium Temperature in Kelvin
		st_rad = Stellar Radius in Sol radi
		st_teff = Effective Temperature in Kelvin
	OUTPUTS:
		Depth in ppm

	from pyastrotools.astro_tools
	Shubham Kanodia 26th January 2023

	"""

	from astropy.modeling import models

	Rsun2Rearth = u.R_sun.to(u.R_earth)

	Depth = (1e6)*((pl_rade/st_rad/Rsun2Rearth)**2) * (models.BlackBody(temperature=pl_eqt*u.K)(wl*u.um) / models.BlackBody(temperature=st_teff*u.K)(wl*u.um)).value

	return Depth


def CalculateSurfaceGravity(pl_masse, pl_rade, pl_masseerr1=0.0, pl_radeerr1=0.0):
	"""
	Calculate the surface gravity for given planetary mass and radius

	INPUTS:

		pl_masse : Planetary mass (Earth masses)
		pl_rade : Planetary radius (Earth radii)
		pl_masseerr1: Planetary mass 1 sigma error (Earth masses): Default = 0
		pl_radeerr1: Planetary radius 1 sigma error (Earth radius): Default = 0

	OUTPUTS:
		g: Surface gravity (cm/s2)

	from pyastrotools.astro_tools
	Shubham Kanodia 23rd Nov 2021

	"""

	pl_rade = (pl_rade*u.R_earth).to(u.cm).value
	pl_radeerr1 = (pl_radeerr1*u.R_earth).to(u.cm).value
	pl_masse = (pl_masse*u.M_earth).to(u.g).value
	pl_masseerr1 = (pl_masseerr1*u.M_earth).to(u.g).value

	pl_rade = ufloat(pl_rade, pl_radeerr1)
	pl_masse = ufloat(pl_masse, pl_masseerr1)

	g = ac.G.cgs.value * pl_masse / (pl_rade**2)

	return g

def CalculateScaleHeight(pl_masse, pl_rade, pl_eqt, pl_masseerr1=0.0, pl_radeerr1=0.0, pl_eqterr1=0.0):
	"""
	Calcualte the planetary scale height

	INPUTS:
		pl_masse : Planetary mass (Earth masses)
		pl_rade : Planetary radius (Earth radii)
		pl_eqt: Planetary equilibrium temperature (K)
		pl_masseerr1: Planetary mass 1 sigma error (Earth masses): Default = 0
		pl_radeerr1: Planetary radius 1 sigma error (Earth radius): Default = 0
		pl_eqterr1: Planetary equilibrium temperature 1 sigma error (K): Default = 0

	OUTPUTS:
		H: Scale Height (km)

	from pyastrotools.astro_tools
	Shubham Kanodia 23rd Nov 2021
	"""

	g = CalculateSurfaceGravity(pl_masse, pl_rade, pl_masseerr1=pl_masseerr1, pl_radeerr1=pl_radeerr1)

	surfacegravity = g/100 # Convert cm/s2 to m/s2
	eqt = ufloat(pl_eqt, pl_eqterr1) # Kelvin


	# Using the mean molecular weight to be 2.2 x m_p for hydrogen molecule
	H = ac.k_B.value * eqt / (ac.m_p.value  * 2.2 * surfacegravity)

	return H/1000


def CalculateCoreMass_Fortney2007(QueryMass, QueryRadiusE, QueryEqT, QueryAge, Plot=False):
	"""
	QueryMass: Total planetary mass (Earth mass)
	QueryRadiusE: Total planetary radius (Earth radius)
	QueryEqT: Equilibrium temperature for planet (K): [Has to lie between 78 K, 1960 K]
	QueryAge: In Gyr. Fortney 2007 options are 0.3 Gyr, 1 Gyr, 4.5 Gyr. Will find the one closest
	"""

	"""
	Table 2 = Giant planet radii at 300 Myr
	Table 3 = Giant planet radii at 1 Gyr
	Table 4 = Giant planet radii at 4.5 Gyr

	from pyastrotools.astro_tools
	Shubham Kanodia 23rd Nov 2021
	"""

	AgeArray = np.array([0.3, 1, 4.5])
	AgeIndex = np.argmin(np.abs(AgeArray-QueryAge))
	TablePath = os.path.join(CodeDir, 'Data', 'Fortney2007_Tab{}.txt'.format(int(AgeIndex+2)))

	Rjup2Rearth = 11.208
	QueryRadius = QueryRadiusE / Rjup2Rearth

	#https://ui.adsabs.harvard.edu/abs/2007ApJ...659.1661F/abstract
	# Grid axes from Fortney 2007
	pl_coremasse = np.array([0, 10, 25, 50, 100])
	pl_totalmasse = np.array([17, 28, 46, 77, 129, 215, 318, 464, 774, 1292, 2154, 3594])
	pl_orbsmax = np.array([0.02, 0.045, 0.1, 1.0, 9.5])
	pl_eqt = np.array([1960, 1300, 875, 260, 78])


	# Open Table and reshape it into 3D array
	df = pd.read_csv(TablePath, delimiter='\t', skiprows=1).replace('-', np.nan)
	tarray = np.array(df.iloc[:,2:]).astype(float)
	t3d = np.reshape(tarray, (5, 5, 12))
	# df.iloc[:,2:]

	x = pl_totalmasse
	y = pl_coremasse
	z = pl_eqt

	# Maskout nans and form mesh grid
	array = np.ma.masked_invalid(t3d)
	xx, yy, zz = np.meshgrid(x, y, z)
	xx = xx.swapaxes(0,1).T
	yy = yy.swapaxes(0,1).T
	zz = zz.swapaxes(0,1).T

	xnew = QueryMass
	ynew = np.arange(0, 100)
	znew = QueryEqT
	np.shape(zz)
	xx1, yy1, zz1 = np.meshgrid(xnew, ynew, znew)
	x1 = xx[~array.mask]
	y1 = yy[~array.mask]
	z1 = zz[~array.mask]
	newarr = array[~array.mask]

	# Interpolate onto grid at known planet mass and EqT with range of core masses
	# GD1 is the pl_radj as a function of core mass
	GD1 = griddata(points=(x1, y1, z1), values=newarr.ravel(),
							  xi=(xx1, yy1, zz1),
								 method='linear')

	CoreMass = interp1d(GD1[:,0,0], ynew, fill_value=(np.nan, 0), bounds_error=False)(QueryRadius)

	if Plot:
		plt.plot(ynew, GD1[:,0,0], label="Interpolated value")
		plt.xlabel("Core Mass $(M_{\oplus}$)")
		plt.ylabel("Planet Radius $(R_J$)")
		plt.axhline(QueryRadius, color='k', linestyle='dashed', label="Input planetary radius")
		plt.legend()

	return CoreMass

def CalculateCoreMass_Thorngren2016(QueryMass):
	"""
	INPUTS:
		QueryMass: Total planetary mass (Jupiter mass)
	OUTPUTS:
		HeavyElementMass: In Earth masses

	from pyastrotools.astro_tools
	Shubham Kanodia 7th May 2023
	"""

	return 57.9*(QueryMass/317.8)**(0.61)




def CalculateCircTimescales_Jackson2008(st_mass, st_rad, pl_masse, pl_rade, pl_orbsmax, pl_orbeccen, Qplanet, Qstar=1e7):
	"""
	Calculate the tidal circularization and inspiral time scales based on Persson et al. 2019 which is based on Jackson et al. 2008
	Equations have been lifted from Caleb's paper (Canas et al. 2021) for TOI-2119

	INPUTS:
		st_mass: Stellar mass in sol mass
		st_rad: Stellar radii in sol radii
		pl_masse: Planetary mass in earth mass
		pl_rade: Planetary radii in earth radii
		pl_orbeccen: Current planetary eccentricity
		pl_orbsmax: Semi Major axis in AU
		Qplanet: Tidal Quality factor for planet
		Qstar: Tidal Quality factor for planet

	OUTPUTS:
		tau_e : Circularization timescale (yrs)
		tau_a :  Inspiral timescale (yrs)

	from pyastrotools.astro_tools
	Shubham Kanodia 23rd Nov 2021
	"""

	st_mass = st_mass * u.M_sun
	st_rad = st_rad * u.R_sun
	pl_rade = pl_rade * u.R_earth
	pl_masse = pl_masse * u.M_earth
	pl_orbsmax = pl_orbsmax * u.au


	invtau_a_star = ( pl_orbsmax**(-13/2) * (9/2) * np.sqrt(ac.G / st_mass) * ((st_rad**5) * pl_masse  / Qstar)).to(1/u.yr) # Deform star by planet
	invtau_a_planet = ( pl_orbsmax**(-13/2) * (63/2) * np.sqrt(ac.G * (st_mass**3)) * ((pl_rade**5) * (pl_orbeccen**2) / pl_masse  / Qplanet)).to(1/u.yr) # Deform planet by star
	tau_a = 1/(invtau_a_star + invtau_a_planet)


	invtau_e_star = ( pl_orbsmax**(-13/2) * (171/16) * np.sqrt(ac.G / st_mass) * ((st_rad**5) * pl_masse  / Qstar)).to(1/u.yr) # Deform star by planet
	invtau_e_planet = ( pl_orbsmax**(-13/2) * (63/4) * np.sqrt(ac.G * (st_mass**3)) * ((pl_rade**5)  / pl_masse  / Qplanet)).to(1/u.yr) # Deform planet by star
	tau_e = 1/(invtau_e_star + invtau_e_planet)

	return tau_e, tau_a


def CalculateCircTimescales_GoldreichSoter1966(pl_masse, pl_rade, st_mass, pl_orbsmax, Q):
	"""
	Calculate the tidal circularization and inspiral time scales based on Goldreich & Soter 1966
	Equation lifted from Waalkes et al. (2021) paper

	INPUTS:
		pl_masse: Planetary mass in earth mass
		pl_rade: Planetary radii in earth radii
		st_mass: Stellar mass in sol mass
		pl_orbsmax: Semi Major axis in AU
		Q: Friction coefficient (Q_jup = 1e5, Q_saturn = 0.6e5, Q_uranus = 0.72e4,
			Q_earth=13, Q_venus = 17, Q_mars = 26, Q_mercury = 190)


	OUTPUTS:
		tau_circ : Circularization timescale (yrs)

	from pyastrotools.astro_tools
	Shubham Kanodia 23rd Nov 2021
	"""

	pl_orbper = calculate_orbperiod(st_mass, pl_orbsmax)

	st_mass = st_mass * u.M_sun
	pl_rade = pl_rade * u.R_earth
	pl_masse = pl_masse * u.M_earth
	pl_orbper = pl_orbper * u.yr
	pl_orbsmax = pl_orbsmax * u.au

	tau_circ = ((2*Q/(63*np.pi)) * pl_orbper * (pl_masse/st_mass) * ((pl_orbsmax/pl_rade)**5)).to(u.yr)

	return tau_circ

def CalculateTidalSpinDownTimescale(pl_massj, pl_radj, st_mass, pl_orbsmax, Qp=1e5, wp=1.7e-4):
	"""
	Calculate the tidal time spin-down timescale based on Eqn 1 from Guillot 1996

	INPUTS:
		pl_massj: Mass of the planet in Jupiter masses
		pl_radj: Radius of the planet in Jupiter radii
		st_mass: Mass of the star in solar masses
		pl_orbsmax: Semi-major axis (AU)
		Qp: Planet's tidal dissipation factor Default is 1e5
		wp: Planet's primordial rotation rate. Default is 1.7e-4/s (Jupiter)
	OUTPUTS:
		Timescale in yr
	"""

	pl_massj = pl_massj * u.M_jup
	pl_radj = pl_radj * u.R_jup
	st_mass = st_mass * u.M_sun
	pl_orbsmax = pl_orbsmax * u.au
	wp = wp/u.s

	Timescale = Qp*((pl_radj**3)/(ac.G*pl_massj))*wp*((pl_massj/st_mass)**2)*((pl_orbsmax/pl_radj)**6)

	return Timescale.to(u.yr)

def CalculateRocheLimit(Mp, Mstar, Rp):
    """
	Calculate Roche Limit based on Equation 2 from Eggleton 1983
	https://ui.adsabs.harvard.edu/abs/1983ApJ...268..368E

    Inputs
    ----------
    Mp :  Planet mass (use astropy quantities)
    Mstar : Stellar Mass (use astropy quantities)
    Rp :  Planet radius (use astropy quantities)
...:
    Returns
    -------
    a_roche : float or array
        Orbital separation where Rp = RL
    """
    q = Mp / Mstar
    q13 = q**(1/3)
    q23 = q13**2

    f_q = 0.49 * q23 / (0.6 * q23 + np.log(1 + q13))

    return Rp / f_q

def CalculateHZ_Kopparapu2013(T_eff, L_star):
    """
    Compute conservative HZ bounds (Runaway GH inner, Maximum GH outer)
    using Kopparapu et al. (2013), Table 3.

    Parameters
    ----------
    T_eff  : float or array — stellar effective temperature [K]
    L_star : float or array — stellar luminosity [L_sun]

    Returns
    -------
    d_inner, d_outer : AU

    Written by Claude AI Sonnet 4.6 on prompting by SK on 2026 October 01
    """
    T_star = T_eff - 5780.0

    # Runaway Greenhouse (inner, conservative)
    Seff_sun_i = 1.0512
    a_i =  1.3242e-4
    b_i =  1.5418e-8
    c_i = -7.9895e-12
    d_i = -1.8328e-15

    # Maximum Greenhouse (outer, conservative)
    Seff_sun_o = 0.3438
    a_o =  5.9942e-5
    b_o =  1.6558e-9
    c_o = -3.0045e-12
    d_o = -5.2983e-16

    Seff_i = Seff_sun_i + a_i*T_star + b_i*T_star**2 + c_i*T_star**3 + d_i*T_star**4
    Seff_o = Seff_sun_o + a_o*T_star + b_o*T_star**2 + c_o*T_star**3 + d_o*T_star**4

    d_inner = np.sqrt(L_star / Seff_i)
    d_outer = np.sqrt(L_star / Seff_o)

    return d_inner, d_outer



def CalculateMdwarfAge_fromProt_Engle2018(Prot, ProtError=0.0, EarlyType=True):
	"""
	Use the scaling relations from Engle and Guinan 2018 to convert stellar rotation period to age

	INPUTS:
		Prot: Rotation period in days
		ProtError: Rotation period error in days
		EarlyType: True: If Spectral Type is M0 or M1, if M2 or later, then False
	OUTPUTS:
		Age: Nominal Age (Gyr)
		Age_Sigma: (Gyr)

	from pyastrotools.astro_tools
	Shubham Kanodia 15th January 2022
	"""

	Prot = ufloat(Prot, ProtError)

	if EarlyType:
		y0 = ufloat(0.365, 0.431)
		a = ufloat(0.019, 0.018)
		b = ufloat(1.457, 0.214)
	else:
		y0 = ufloat(0.012, 0.221)
		a = ufloat(0.061, 0.002)
		b = ufloat(1.0, 0.0)

	Age = y0 + a*(Prot**b)

	return Age.n, Age.s


def CalculateMdwarfAge_fromProt_Engle2023(Prot, ProtError=0.0, MdwarfSpectralSubType=1.0):
	"""
	Use the scaling relations from Engle and Guinan 2023 to convert stellar rotation period to age

	INPUTS:
		Prot: Rotation period in days
		ProtError: Rotation period error in days
		MdwarfSpectralSubType: Spectral Subtype ranging from 0 to 6.5
	OUTPUTS:
		Age: Nominal Age (Gyr)
		Age_Sigma: (Gyr)

	from pyastrotools.astro_tools
	Shubham Kanodia 4th July 2023
	"""

	Prot = ufloat(Prot, ProtError)

	if MdwarfSpectralSubType <= 2:
		if Prot < 24.0379:
			a = ufloat(0.0621, 0.0025)
			b = ufloat(-1.0437, 0.0394)
			Age = a*Prot + b
		else:
			a = ufloat(0.0621, 0.0025)
			b = ufloat(-1.0437, 0.0394)
			c = ufloat(-0.0533, 0.0026)
			d = ufloat(24.0379, 0.8042)
			Age = a*Prot + b + c*(Prot - d)

	elif MdwarfSpectralSubType <= 4:
		if Prot < 24.1823:
			a = ufloat(0.0561, 0.0012)
			b = ufloat(-0.8900, 0.0188)
			Age = a*Prot + b
		else:
			a = ufloat(0.0561, 0.0012)
			b = ufloat(-0.8900, 0.0188)
			c = ufloat(-0.0521, 0.0013)
			d = ufloat(24.1823,0.4384)
			Age = a*Prot + b + c*(Prot - d)

	elif MdwarfSpectralSubType <= 6.5:
		if Prot < 25.4500:
			a = ufloat(0.0251, 0.0022)
			b = ufloat(-0.1615, 0.0309)
			Age = a*Prot + b
		else:
			a = ufloat(0.0251, 0.0022)
			b = ufloat(-0.1615, 0.0309)
			c = ufloat(-0.0212, 0.0022)
			d = ufloat(25.4500,2.4552)
			Age = a*Prot + b + c*(Prot - d)

	else: print("M dwarf Spectral Type < 6.5"); return None, None

	return (10**Age).n, (10**Age).s


def CalculateHillRadius(pl_orbsmax, pl_masse, st_mass, pl_orbeccen=0.0):
	"""
	Calculate the Hill Radius

	INPUTS:
		pl_orbsmax:  Semi-major axis of the smaller object (AU)
		pl_masse: Mass of the smaller object (Earth mass)
		st_mass: Mass of the larger object (Solar mass)
		pl_orbeccen: Eccentricity of the smaller object. Default is 0.0

	OUTPUTS:
		r_hill: Hill Radius (km)

	from pyastrotools.astro_tools
	Shubham Kanodia 26th May 2022
	"""

	st_mass = st_mass * u.M_sun
	pl_masse = pl_masse * u.M_earth
	pl_orbsmax = pl_orbsmax * u.au


	r_hill = pl_orbsmax*(1-pl_orbeccen) * (((pl_masse/3/st_mass).to(u.m/u.m))**(1/3))

	return r_hill.to(u.km).value


Test = r"""
pl_orbeccen = 0.1
pl_rade = 6
pl_masse = 30
pl_orbper = 11.5
pl_orbsmax = 0.1
st_mass = 1
pl_orbeccenerr1 = 0


3757
pl_orbeccen = 0.14
pl_rade = 12
pl_masse = 85.3
pl_orbper = 3.438
pl_orbsmax = 0.03845
pl_orbeccenerr1 = 0.00
st_mass = 0.64
pl_insol = 55.4


5205
pl_orbeccen = 0.02
pl_orbeccenerr1 = 0.017
pl_rade = 11.6
pl_masse = 343
pl_orbper = 1.63
st_mass = 0.394
pl_insol = 49
pl_orbsmax = 0.0199

redQ = 1e5
epsilon = 0.0
"""
"""
7149
pl_orbeccen = 0.078
pl_orbeccenerr1 = 0.048
pl_rade = 13.2
pl_orbsmax = 0.02603
pl_orbper = 2.65206166
pl_insol = 20.6
st_mass = 0.344
redQ = 1e5
"""



def CalculateTidalLuminosity(pl_orbeccen, pl_rade, pl_orbsmax, pl_orbper, pl_insol, st_mass, redQ,
	pl_orbeccenerr1=0.0, epsilon=0):
	"""
	Calculate the tidal luminosity using equations from Leconte et al. 2010 (also given in Millholand 2020)

	INPUTS:
		pl_orbeccen, pl_orbeccenerr1 = Eccentricity of planet, with the default error = 0
		pl_rade = Radius of the planet [Earth radius]
		pl_orbsmax = Semi-major axis [AU]
		pl_orbper = Orbital Period [d]
		pl_insol = Planetary insolation [S_earth]

	OUTPUTS:
		L_tide = Power imparted by the tidal forces [Watts]
		L_irradiance = Power imparted on the planet due to bolometric luminosity
		L_tide/L_irradiance = Ratio of the two
		T_tides = Temperature due to tides, assuming L = 4*pi*rp^2 T_tide^4

	from pyastrotools.astro_tools
	Shubham Kanodia 26th May 2022
	"""

	pl_orbeccen = ufloat(pl_orbeccen, pl_orbeccenerr1)
	pl_rade = pl_rade * u.R_earth
	pl_orbper = pl_orbper * u.d
	pl_orbsmax = pl_orbsmax * u.au
	st_mass = st_mass * u.M_sun

	N_a_e = (1 + ((31/2)*(pl_orbeccen**2)) + ((255/8)*(pl_orbeccen**4)) +
		((185/16)*(pl_orbeccen**6)) + ((25/64)*(pl_orbeccen**8))) / ((1-(pl_orbeccen**2))**(15/2))

	N_e = (1 + ((15/2)*(pl_orbeccen**2)) + ((45/8)*(pl_orbeccen**4)) +
		((5/16)*(pl_orbeccen**6)) ) / ((1-(pl_orbeccen**2))**(6))

	Omega_e = (1 + ((3)*(pl_orbeccen**2)) + ((3/8)*(pl_orbeccen**4))) / ((1-(pl_orbeccen**2))**(9/2))

	n = 2*np.pi/pl_orbper

	K = (3*n/2) * (3/(2*redQ)) * (ac.G*st_mass*st_mass/pl_rade) * ((pl_rade/pl_orbsmax)**6)
	K = K.to(u.W)

	L_tide = 2*K*(N_a_e - (N_e*N_e*2*(np.cos(np.deg2rad(epsilon))**2))/(Omega_e * (1 + (np.cos(np.deg2rad(epsilon))**2))))

	# 1360 W/m2 is the solar flux constant
	L_irr = pl_insol * (1360*u.W/(u.m**2)) * (2*np.pi*pl_rade**2)
	L_irr = L_irr.to(u.W)

	T_tides = ((L_tide / (ac.sigma_sb * (pl_rade**2) * (4*np.pi)) )**(1/4)).to(u.K)

	# print("N_a_e = {:.5f}".format(N_a_e.n))
	# print("N_e = {:.5f}".format(N_e.n))
	# print("Omega_e  = {:.5f}".format(Omega_e.n))

	return L_tide, L_irr, L_tide/L_irr, T_tides



def GetUVW_Membership(RA, Dec, ConeRadius=60,
	AbsRV=None, e_AbsRV=None, verbose=True):
	'''
	Get UVW membership using galpy
	Assumes the brightest thing within the 60" is the target star

	Inputs:
	RA, Dec =  In degrees
	ConeRadius = Cone radius to search (in arcseonds)
	AbsRV, e_AbsRV = Bulk absolute velocity and error [km/s]. Default is None, but can specify values to overwrite the Gaia values
	verbose  = If True, will print the values

	'''

	from astropy.coordinates import SkyCoord
	from astroquery.gaia import Gaia
	import galpy
	from galpy.util import bovy_coords

	coord = SkyCoord(ra=RA, dec=Dec, unit=(u.degree, u.degree), frame='icrs')
	j = Gaia.cone_search_async(coord, radius=ConeRadius*u.arcsec)
	r = j.get_results()

	Columns = ['dist', 'source_id', 'solution_id',
		'ra', 'ra_error', 'dec', 'dec_error',
		'parallax', 'parallax_error', 'pmra', 'pmra_error', 'pmdec', 'pmdec_error',
		'teff_val', 'lum_val', 'phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag',
		'astrometric_excess_noise', 'astrometric_excess_noise_sig',
		'radial_velocity', 'radial_velocity_error',]

	t = r[Columns].to_pandas()
	t_sorted = t.sort_values("parallax", ascending=False)

	result = {}
	result['PMRA'] = [t_sorted['pmra'].iloc[0]] # mas/year
	result['PMDEC'] = [t_sorted['pmdec'].iloc[0]] # mas/year
	result['RA_deg'] = [t_sorted['ra'].iloc[0]]
	result['DEC_deg'] = [t_sorted['dec'].iloc[0]]
	result['PLX_VALUE'] = [t_sorted['parallax'].iloc[0]] # mas
	result['PLX_ERROR'] = [t_sorted['parallax_error'].iloc[0]]

	if AbsRV is not None:
		result['RV_VALUE']  = [AbsRV]
		result['RVZ_ERROR'] = [e_AbsRV]
	else:
		result['RV_VALUE'] = [t_sorted['radial_velocity'].iloc[0]] # km/s
		result['RVZ_ERROR'] = [t_sorted['radial_velocity_error'].iloc[0]] # km/s

	# Required for covariance between PMRA and PMDec. Bit arbitrary
	result['PM_ERR_MAJA'] = [0.02]
	result['PM_ERR_MINA'] = [0.02]

	pms_lb = bovy_coords.pmrapmdec_to_pmllpmbb(result['PMRA'][0],result['PMDEC'][0],result['RA_deg'][0],result['DEC_deg'][0],degree=True)
	pml,pmb = pms_lb[0], pms_lb[1]

	lbs = bovy_coords.radec_to_lb(result['RA_deg'][0],result['DEC_deg'][0],degree=True)
	l,b = lbs[0],lbs[1]

	cov_pmrapmdec = np.array([[result['PM_ERR_MAJA'][0]**2.,0.],[0.,result['PM_ERR_MINA'][0]**2.]])

	cov_pmlpmb = bovy_coords.cov_pmrapmdec_to_pmllpmbb(cov_pmrapmdec, result['RA_deg'][0],result['DEC_deg'][0],degree=True)

	dist = 1./result['PLX_VALUE'][0]
	rv = result['RV_VALUE'][0]
	rverr = result['RVZ_ERROR'][0]
	plx = result['PLX_VALUE'][0]
	plxerr = result['PLX_ERROR'][0]

	if verbose:
		print('l,b: {}, {}'.format(l,b))
		print('pml,pmb: {}, {}'.format(pml,pmb))
		print('rv km/s, dist kpc: {}, {}'.format(rv,dist))

	out_uvw = bovy_coords.vrpmllpmbb_to_vxvyvz(rv,
										  pml,pmb,l,b,dist,
										  degree=True)
	out_cov = bovy_coords.cov_dvrpmllbb_to_vxyz(plx,plxerr,rverr,pml,pmb,cov_pmlpmb,l,b,plx=True,degree=True)

	if verbose:
		print("U,V,W velocity km/s {:.3f} {:.3f} {:.3f} ".format(*out_uvw))
		print("U,V,W velocity uncertainties km/s = {:.3f} {:.3f} {:.3f}".format(*np.diag(np.sqrt(out_cov))))

	uvw = out_uvw
	error_uvw = np.diag(np.sqrt(out_cov))

	LSRVelocity = [11.1, 12.24, 7.25]
	ErrorInLSR = [0.72, 0.47, 0.37]

	if verbose:
		print("Galactic Velocities in LSR {:.2f}\pm{:.2f}, {:.2f}\pm{:.2f}, {:.2f}\pm{:.2f}".format(uvw[0]+LSRVelocity[0],np.sqrt(error_uvw[0]**2 + ErrorInLSR[0]),
																																											uvw[1]+LSRVelocity[1],np.sqrt(error_uvw[1]**2 + ErrorInLSR[1]),
																																											uvw[2]+LSRVelocity[2],np.sqrt(error_uvw[2]**2 + ErrorInLSR[2])))

	U, V, W = uvw
	e_U, e_V, e_W = error_uvw

	# LSR from Schonrich 2010
	# https://academic.oup.com/mnras/article/403/4/1829/1054839
	U += 11.10 # +- 0.72
	V += 12.24 # +- 0.47
	W += 7.25 # +- 0.37

	df = pd.read_csv(os.path.join(CodeDir, 'Data',"Bensby2014_A1.csv"))
	df = df.set_index('Population').T


	def Probability(p):
		"""
		p = 'ThinDisk' or 'ThickDisk' or 'Halo'
		Outputs the
		"""


		k = 1/(df[p].sigma_u * df[p].sigma_v * df[p].sigma_w * ((2*np.pi)**(3/2)))

		deltaU = ((U - df[p].U_asym)**2)/(2*df[p].sigma_u*df[p].sigma_u)
		deltaV = ((V - df[p].V_asym)**2)/(2*df[p].sigma_v*df[p].sigma_v)
		deltaW = ((W)**2)/(2*df[p].sigma_v*df[p].sigma_v)

		f = k*np.exp(-deltaU - deltaV - deltaW)

		P = f*df[p].X

		return P

	if verbose:
		print("Probability of Thin Disk to Thick Disk = {:.3f}".format(Probability("ThinDisk")/Probability("ThickDisk")))
		print("Probability of Thin Disk to Halo = {:.3f}".format(Probability("ThinDisk")/Probability("Halo")))
		print("Probability of Thin Disk to Hercules = {:.3f}".format(Probability("ThinDisk")/Probability("Hercules")))


	output = {}
	output['UVW_bary'] = uvw
	output['e_UVW_bary'] = error_uvw
	output['UVW_LSR'] = U, V, W
	output['e_UVW_LSR'] = np.sqrt(error_uvw[0]**2 + ErrorInLSR[0]), np.sqrt(error_uvw[1]**2 + ErrorInLSR[1]), np.sqrt(error_uvw[2]**2 + ErrorInLSR[2])
	output['ProbThinDisk'] = Probability("ThinDisk")
	output['ProbThickDisk'] = Probability("ThickDisk")
	output['ProbHalo'] = Probability("Halo")
	output['ProbHercules'] = Probability("Hercules")

	return output


def mass_100_percent_iron_planet(logRadius):
	"""
	This is from 100% iron curve of Fortney, Marley and Barnes 2007; solving for logM (base 10) via quadratic formula.
	\nINPUT:
		logRadius : Radius of the planet in log10 units
	OUTPUT:

		logMass: Mass in log10 units for a 100% iron planet of given radius
	"""

	Mass_iron = (-0.4938 + np.sqrt(0.4938**2-4*0.0975*(0.7932-10**(logRadius))))/(2*0.0975)
	return Mass_iron

def radius_100_percent_iron_planet(logMass):
	"""
	This is from 100% iron curve from Fortney, Marley and Barnes 2007; solving for logR (base 10) via quadratic formula.
	\nINPUT:
		logMass : Mass of the planet in log10 units
	OUTPUT:

		logRadius: Radius in log10 units for a 100% iron planet of given mass
	"""

	Radius_iron = np.log10((0.0975*(logMass**2)) + (0.4938*logMass) + 0.7932)
	return Radius_iron


def ConvertMetallicityNumberFractionAndMassFraction(Z_to_H=None, Z=None):
	"""
	Atmospheric metallicity is typically reported as [Z/H] times solar, which is an abundance and a number fraction.
	This is NOT a metallicity mass fraction Z.

	The code below calculates Z (mass fraction) from Z_to_H (number fraction) or vice versa depending on the input.

	Using Thorngren & Fortney 2019, Eqn 3, and the following constants:
	1) Y/X ratio of 0.3383 (He/H mass fraction),
	2) mean molecular mass of Hydrogen (mu_H) as 2
	3) number fraction of metals to hydrogen for the Sun Z_to_H_sol = 1.04e-3 (from Asplund et al. 2009, but DOUBLE CHECK)

	and the assumption for metals (mu_Z) = 18 (assuming mu_Z = mu_H2O)

	Inputs (ONLY ONE of the below):
		Z_to_H = Number fraction of metals relative to Hydrogen, times the Sun.  For example, Z_to_H = 80 is a metal number fraction of 80x the Sun
		Z = Mass fraction of metals. For reference Z_sol = 0.014 (Asplund 2009)

	Shubham Kanodia 26th June 2024
	"""

	YX = 0.3383
	mu_H2 = 2
	mu_H2O = 18
	Z_to_H_sol = 1.04e-3 # DOUBLE CHECK

	if Z_to_H is not None:
		Z = 1 / (1 + ((1 + YX)/(mu_H2O/mu_H2) / (Z_to_H * Z_to_H_sol)))
	else:
		Z_to_H = (((1 + YX)/(mu_H2O/mu_H2))  / (1/Z - 1))  / Z_to_H_sol

	return Z_to_H, Z

def CalcPmodeNuMax(Mstar, Rstar, Teff):
	"""
	Based on Eqn 10 from Kjeldsen & Bedding 1995, calculate the maximum frequency for p-mode oscillations
	Input:
		Mstar: Stellar mass in solar units
		Rstar: Stellar radius in solar units
		Teff: Effective Temperature in K

	Output:
		nu_max: Scaling the solar nu_max of 3090 uHz
	"""
	return ((Mstar/(Rstar**2))*np.sqrt(5777/Teff))*3090

def CalcPmodeDeltaNuMax(Mstar, Rstar):
	"""
	Calculate the P-mode oscillation spacing by scaling the solar DeltaNuMax = 135.1 uHz
	Based on Eqn 2 from Gupta et al. 2022
	Input:
	Mstar: Stellar mass in solar units
	Rstar: Stellar radius in solar units

	Output:
		DeltaNuMax: Oscillation Mode spacing

	"""

	DeltaNuMaxSolar = 135.1 # uHz
	DeltaNuMax = DeltaNuMaxSolar * np.sqrt((Mstar/Rstar**3))
	return DeltaNuMax



def CalcPmodePhotAmp(Mstar, Lstar, Teff, Aphot_Sun=2.125):
	"""
	Calculate the photometric amplitude for radial l=0 P-mode oscillations in a given bandpass
	Based on Eqns 3,4,5 from Gupta et al. 2022

	Input:
		Mstar: Stellar mass in solar units
		Lstar: Stellar luminosity in solar units
		Teff: Effective Temperature in K
		Aphot_Sun: Photometric amplitude for the Sun in given bandpass

	Output:
		Aphot: Photometric amplitude for the star scaled from the Sun

	"""
	Tred = 8907*(Lstar**(-0.093))
	Beta = 1 - np.exp(-(Tred - Teff)/1550)
	s = 1
	Aphot = Aphot_Sun*Beta*(Lstar**s)*(Mstar**(-s))*((Teff/5777)**(-2))
	return Aphot


def GaiaDR3_G_GRVS(c): 
	"""
	Input:
		c = G - G_RP
	Output:
		G - G_RVS 
	Based on Gaia DR3; Sartoretti+2023 Eqs. 9 (<=1.2) and 10 (>1.2).
	NaN outside -0.15 <= G-G_RP <= 1.7.
	"""
	c = np.asarray(c, float)
	blue = np.polyval([-0.0867, -0.0330, -0.2852, -0.0397], c)
	red  = np.polyval([2.6089, -9.0532, 10.0187, -4.0618], c)
	out = c - np.where(c <= 1.2, blue, red)

	return np.where((c >= -0.15) & (c <= 1.7), out, np.nan)



def Gaia_RVS_Performance(GRVS, Teff, Logg, Release="dr4", NTransits=None,
                         Background="pygaia"):
    """Gaia RVS radial-velocity uncertainty and expected signal-to-noise.

    Model: ESA Gaia science performance pages (spectroscopic section,
    updated 2022 from DR3), fitting the DR3 data of Katz et al. 2023,
    A&A 674, A5 (their Fig. 9; subsample boxes in their Figs. E.1/F.1).
    https://www.cosmos.esa.int/web/gaia/science-performance

    The coefficients and the (Teff, logg) box geometry below -- including
    the per-edge open/closed conventions and the split of g4 into two logg
    boxes -- are taken from PyGaia (Anthony G.A. Brown, BSD-3-Clause),
    src/pygaia/errors/spectroscopic.py and
    src/pygaia/errors/data/rv_uncertainty_model_coeffs.json, the official
    implementation of the ESA model. The box selection here is a direct
    port of PyGaia's `_in_interval` logic and the loop that applies it,
    so sigma_rv agrees with
    `pygaia.errors.spectroscopic.radial_velocity_uncertainty` exactly
    (verified on every box edge for dr3/dr4/dr5).
    https://github.com/agabrown/PyGaia

    This exists because PyGaia computes the expected S/N internally and
    discards it, returning sigma_rv alone, and because its API fixes
    rv_nb_transits at 32 (DR4) or 64 (DR5).

	Written by Claude AI Opus 5 on prompting by SK on 2026 September 30

    Parameters
    ----------
    GRVS, Teff, Logg : float or array_like
        G_RVS (mag), effective temperature (K), surface gravity (dex).
        Broadcast against each other.
    Release : {"dr3", "dr4", "dr5"}
        "dr3" uses the published-error relation, an exponential in
        magnitude that does NOT involve S/N. "dr4"/"dr5" use the
        S/N -> sigma mapping.
    NTransits : int, optional
        rv_nb_transits. Defaults to 18 (DR3 median), 32 (DR4), 64 (DR5).
        Pass 1 for DR4 epoch radial velocities.
    Background : {"pygaia", "esa"}
        Background scaling in the S/N. PyGaia scales the background term
        by the across-scan read count (10 for G_RVS <= 7, else 1); the
        ESA page's prose instead fixes N_AC_PIXELS = 10 there and varies
        only the read-noise term. Identical for G_RVS <= 7, then
        diverging to ~1.9x in S/N by G_RVS = 16. Default reproduces
        PyGaia; affects sigma_rv for dr4/dr5 only.

    Returns
    -------
    sigma_rv : float or ndarray
        Radial-velocity uncertainty (km/s). NaN outside the model's
        validity: Teff/logg off the subsample grid, GRVS > 14 or
        sigma_rv > 20 for dr3, GRVS > 16 or (GRVS > 12 and Teff > 7000)
        for dr4/dr5.
    snr : float or ndarray
        rv_expected_sig_to_noise. Always computed from the photon budget,
        so returned even where sigma_rv is NaN. For dr3 it is reported
        for information only -- that release's sigma_rv is not derived
        from it. 
		SNR returned is per Gaia sample, i.e., 1 AL pixel x 10 AC pixels. 
		To convert to per reoslution element (~ 3 pixels), multiply by 1.74 ()

    Examples
    --------
    >>> Gaia_RVS_Performance(14.0, 4600, 1.0, "dr3")[0]   # docs case
    5.63...
    >>> Gaia_RVS_Performance(11.0, 3400, 4.8, "dr4")      # M-dwarf host
    (0.41..., 68.2...)
    """
    # --- instrument constants (ESA performance page; identical in PyGaia)
    ZP = 21.317            # G_RVS zero point, mag
    EXPTIME = 4.4167032    # s per CCD
    NSPEC = 3              # spectra per transit
    PIXW = 0.02453         # along-scan pixel width, nm
    BANDW = 24.0           # 870.0 - 846.0, nm
    BKG = 4.7              # median background, e-/pixel
    RON = 3.2              # read-out noise, e-
    NAC_BRIGHT, NAC_FAINT = 10, 1   # AC samples for GRVS <= 7, else
    NB_TRANSITS = {"dr3": 18, "dr4": 32, "dr5": 64}

    # --- subsample boxes and coefficients (PyGaia's JSON, verbatim)
    # (teff_lo, teff_hi, closed), (logg_lo, logg_hi, closed),
    # dr3 (a, b, sfloor, grvs0), dr45 (f, sfloor, sbreak, snrbreak, g, k)
    MODEL = {
        "d1":  ((3000, 4000, "left"), (4.0, 5.0, "both"),
                (0.95, 5.0, 0.32, 13.5), (-0.99, 0.31, 1.10, 27.0, -5.00, 20.0)),
        "d2":  ((4000, 5000, "left"), (4.0, 5.0, "both"),
                (0.90, 5.0, 0.13, 14.0), (-0.98, 0.11, 0.96, 27.0, -3.33, 20.0)),
        "d3":  ((5000, 6000, "left"), (3.5, 5.0, "both"),
                (0.90, 7.0, 0.13, 14.0), (-0.95, 0.11, 1.10, 27.0, -3.30, 20.0)),
        "d4":  ((6000, 7000, "left"), (3.5, 5.0, "both"),
                (0.85, 9.0, 0.13, 14.0), (-0.95, 0.12, 1.32, 27.0, -3.18, 20.0)),
        "d5":  ((7000, 8000, "left"), (3.5, 5.0, "both"),
                (0.80, 5.0, 0.45, 12.0), (-0.93, 0.20, 4.25, 27.0, -2.85, 20.0)),
        "d6":  ((8000, 10000, "left"), (3.5, 5.0, "both"),
                (0.80, 11.0, 0.80, 12.0), (-1.02, 0.28, 6.10, 38.0, -2.90, 20.0)),
        "d7":  ((10000, 14500, "both"), (3.5, 5.0, "both"),
                (1.00, 3.0, 1.00, 10.0), (-1.59, 0.38, 8.60, 40.0, -3.30, 20.0)),
        "g1":  ((3000, 4750, "both"), (-0.5, 1.0, "left"),
                (1.00, 6.0, 0.16, 14.0), (-1.02, 0.15, 0.41, 38.0, -3.50, 20.0)),
        "g2":  ((3500, 5250, "both"), (1.0, 2.0, "left"),
                (1.00, 5.5, 0.13, 14.0), (-1.01, 0.13, 0.26, 60.0, -4.10, 20.0)),
        "g3":  ((4000, 5500, "both"), (2.0, 3.0, "left"),
                (1.00, 6.0, 0.12, 14.0), (-1.06, 0.12, 0.29, 60.0, -4.20, 20.0)),
        "g4a": ((4500, 5500, "both"), (3.0, 3.5, "left"),
                (1.00, 7.0, 0.12, 14.0), (-1.11, 0.12, 0.31, 60.0, -4.20, 20.0)),
        "g4b": ((4500, 5000, "left"), (3.5, 4.0, "left"),
                (1.00, 7.0, 0.12, 14.0), (-1.11, 0.12, 0.31, 60.0, -4.20, 20.0)),
    }

    def in_interval(a, left, right, closed="both"):
        """Port of PyGaia's `_in_interval`."""
        if left > right:
            raise ValueError("left must be <= right")
        if closed == "both":
            return (a >= left) & (a <= right)
        if closed == "left":
            return (a >= left) & (a < right)
        if closed == "right":
            return (a > left) & (a <= right)
        if closed == "neither":
            return (a > left) & (a < right)
        raise ValueError("closed must be both|neither|left|right")

    # --- validate and shape inputs
    rel = str(Release).lower()
    if rel not in NB_TRANSITS:
        raise ValueError('Release must be "dr3", "dr4" or "dr5"')
    if Background not in ("pygaia", "esa"):
        raise ValueError('Background must be "pygaia" or "esa"')

    g, t, lg = (np.asarray(x, dtype=float) for x in (GRVS, Teff, Logg))
    if not (g.shape == t.shape == lg.shape):
        g, t, lg = np.broadcast_arrays(g, t, lg)
    scalar = g.ndim == 0
    g, t, lg = (np.atleast_1d(x).astype(float) for x in (g, t, lg))

    n = NB_TRANSITS[rel] if NTransits is None else NTransits

    # --- expected S/N: rv_expected_sig_to_noise
    signal = (10.0 ** (0.4 * (ZP - g)) * EXPTIME * NSPEC * n
              * (PIXW / BANDW))
    reads = np.where(g <= 7, NAC_BRIGHT, NAC_FAINT)   # 2D windows below 7
    n_bkg = reads if Background == "pygaia" else NAC_BRIGHT
    snr = signal / np.sqrt(signal
                           + BKG * NSPEC * n * n_bkg
                           + RON * RON * NSPEC * n * reads)

    # --- sigma_rv, per subsample box
    sigma = np.full(g.shape, np.nan)
    for (t_lo, t_hi, t_cl), (l_lo, l_hi, l_cl), c3, c45 in MODEL.values():
        m = in_interval(t, t_lo, t_hi, t_cl) & in_interval(lg, l_lo, l_hi, l_cl)
        if not np.any(m):
            continue
        if rel == "dr3":
            # sigma = sfloor + b * exp(a * (GRVS - GRVS0))
            a, b, sfloor, grvs0 = c3
            sigma[m] = sfloor + b * np.exp(a * (g[m] - grvs0))
        else:
            # two branches in S/N, joined by a tanh at snrbreak
            f, sfloor, sbreak, snrbreak, gg, k = c45
            x = np.log10(snr[m]) - np.log10(snrbreak)
            lo = sbreak * (snr[m] / snrbreak) ** f
            hi = sfloor + (sbreak - sfloor) * np.exp(gg * x)
            h = (1.0 + np.tanh(k * x)) / 2.0
            sigma[m] = h * hi + (1.0 - h) * lo

    # --- model validity masks (PyGaia's)
    if rel == "dr3":
        sigma[(g > 14) | (sigma > 20.0)] = np.nan
    else:
        sigma[g > 16] = np.nan
        sigma[(g > 12) & (t > 7000)] = np.nan

    if scalar:
        return float(sigma[0]), float(snr[0])
    return sigma, snr