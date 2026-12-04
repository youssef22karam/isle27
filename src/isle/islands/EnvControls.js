// EnvControls.js — sun / time / clouds / weather controls (my glue).
//
// The values, ranges and push-semantics are tidewater's own, copied from
// the game's panel (src/ui/AppUI.js): the SEA preset table, the slider
// definitions, and the spectrum() / whitecaps() / clarity() functions that
// push panel values into the simulation. AppUI.js itself is not imported
// (it drives the game's full tabbed UI framework, which this build does
// not carry); this module is the same binding layer, written against the
// same live objects the game reads:
//
//   fft.local.windSpeed / windDirection / fetch, fft.swell.scale,
//   fft.choppiness.value, fft.foamBias / foamDecay (derived),
//   fft.updateSpectrumUniforms(), G.windDir / G.windSpeed,
//   G.waterAbsorption / G.waterScattering (derived from clarity),
//   shore.amplitude / period / gamma / curl (.value),
//   breakers.params.spray / sheet (.value), caustics.strength.value,
//   clouds.coverage / cirrus (.value),
//   settings.timeOfDay / sunAzimuth / timeSpeed.
//
// The state object holds plain numbers (exactly like AppUI's `s`); every
// write goes through setValue()/applyPreset().
//
// THE TWO BARS. The sea is steered by two values, as in sea1
// (github.com/youssef22karam/sea1):
//   storm      0 .. 1   "Storm intensity". Drives the open sea's spectrum
//                       (sea1's REF table: wind sea 11 -> 19 m/s over 120 ->
//                       300 km, swell 6 -> 12 m/s over 600 -> 900 km,
//                       choppiness 0.9 -> 2) AND tidewater's surf through its
//                       own Conditions presets (Breezy at 0, Choppy at 0.5,
//                       Storm at 1: amplitude 0.34 / 0.56 / 0.90 m, period
//                       9 / 8.5 / 12 s, wind 7 / 12 / 20 m/s, whitecaps), and
//                       draws the cloud deck over and stirs up the water.
//   seaHeight  0.2..2.5 "Wave height": sea1's wave-height factor. Scales the
//                       open sea and the surf together.
// The sea does not jump to a new bar position: storm is eased over ~5 s and
// height over ~0.8 s (sea1's own easing), each frame, in advanceTime().
// Wind, choppiness, whitecaps and wave period follow the storm bar until
// their own slider is moved; moving the storm bar (or a preset) hands them
// back to it.
import { SEA1, SHORE, seaHs, shoreAmplitude, stormCurve, breakerHeight, clamp, lerp, sstep } from '../water/SeaState.js';

// ---------------------------------------------------------------- presets
// VERBATIM from tidewater's ui/AppUI.js (the SEA table).
export const SEA_PRESETS = {
	// tidewater's Calm: its 0.18 m surf is Breezy's at 0.53 of the height; its own wind, period and whitecaps
	Calm: { storm: 0, seaHeight: 0.53, manual: { wind: 3.5, chop: 0.75, period: 11, whitecaps: 0.2 } },
	Breezy: { storm: 0, seaHeight: 1 },
	Choppy: { storm: 0.5, seaHeight: 1 },
	Storm: { storm: 1, seaHeight: 1 },
};
export const SEA_PRESET_ORDER = [ 'Calm', 'Breezy', 'Choppy', 'Storm' ];

// what the storm bar drives, until that slider is moved by hand
export const STORM_DRIVEN = {
	wind: ( s ) => stormCurve( SHORE.wind, s ),
	chop: ( s ) => lerp( SEA1.calm.chop, SEA1.storm.chop, s ),
	whitecaps: ( s ) => stormCurve( SHORE.whitecaps, s ),
	period: ( s ) => stormCurve( SHORE.period, s ),
};

// ------------------------------------------------------- slider definitions
// Names, ranges, steps and units from tidewater's ui/AppUI.js (Sea state /
// Water / Surf folders and the Sky tab's Sun / Atmosphere folders) and, for
// the two bars, sea1's. `fmt` names a display formatter implemented by the
// HUD:  'time' -> HH:MM   'percent' -> Math.round(v*100) + '%'
//       'storm' -> percent + what that sea is called   'seaHeight' -> x factor
// `drives: true` = the other sliders are re-read after this one moves.
export const ENV_SLIDERS = [
	// Sun (AppUI's Sky tab)
	{ key: 'time', group: 'sun', label: 'Time of day', min: 0, max: 24, step: 0.05, fmt: 'time' },
	{ key: 'azimuth', group: 'sun', label: 'Sun azimuth', min: - 180, max: 180, step: 1, unit: '°' },
	// Atmosphere (AppUI's Sky tab)
	{ key: 'clouds', group: 'clouds', label: 'Cloud cover', min: 0, max: 1, step: 0.01, fmt: 'percent' },
	{ key: 'cirrus', group: 'clouds', label: 'Cirrus', min: 0, max: 1, step: 0.01, fmt: 'percent' },
	// The two bars (sea1)
	{ key: 'storm', group: 'sea', label: 'Storm intensity', min: 0, max: 1, step: 0.01, fmt: 'storm', drives: true },
	{ key: 'seaHeight', group: 'sea', label: 'Wave height', min: SEA1.heightMin, max: SEA1.heightMax, step: 0.01, fmt: 'seaHeight', drives: true },
	// Sea state (AppUI's Ocean tab)
	{ key: 'wind', group: 'weather', label: 'Wind speed', min: 0.5, max: 30, step: 0.1, unit: 'm/s' },
	{ key: 'windDir', group: 'weather', label: 'Wind direction', min: 0, max: 360, step: 1, unit: '°' },
	{ key: 'chop', group: 'weather', label: 'Choppiness', min: 0, max: 2.5, step: 0.01 },
	{ key: 'whitecaps', group: 'weather', label: 'Whitecaps', min: 0, max: 1, step: 0.01 },
	{ key: 'clarity', group: 'weather', label: 'Clarity', min: 0.3, max: 2, step: 0.01 },
	// Surf (AppUI's Shore tab)
	{ key: 'period', group: 'weather', label: 'Surf period', min: 5, max: 16, step: 0.1, unit: 's' },
	{ key: 'gamma', group: 'weather', label: 'Breaking depth ratio', min: 0.5, max: 1.1, step: 0.01 },
	{ key: 'curl', group: 'weather', label: 'Curl', min: 0, max: 1.5, step: 0.01 },
	{ key: 'caustics', group: 'weather', label: 'Caustics intensity', min: 0, max: 2, step: 0.01 },
];

// keys whose manual adjustment marks the weather as custom (preset off)
export const WEATHER_KEYS = [ 'storm', 'seaHeight', 'wind', 'windDir', 'fetch', 'chop', 'swell', 'whitecaps', 'clarity', 'surf', 'period', 'gamma', 'curl', 'spray', 'lip', 'caustics' ];

// ------------------------------------------------------------- time speed
// Stepped cycle rates. tidewater's own panel exposes timeSpeed as a log
// slider over 0.002..1 hours per real second (its T-key toggle defaults
// to 0.05 h/s = a full day in 8 minutes); these steps sit inside that
// range and are labelled by the day length they produce.
export const TIME_SPEED_STEPS = [
	{ value: 0.01, label: '40 min/day' },
	{ value: 0.05, label: '8 min/day' },
	{ value: 0.25, label: '96 s/day' },
	{ value: 1, label: '24 s/day' },
];
export const DEFAULT_TIME_SPEED = 0.01; // a full day in 40 minutes

export function formatTimeOfDay( h ) {

	const t = ( ( h % 24 ) + 24 ) % 24;
	const hh = Math.floor( t );
	const mm = Math.floor( ( t - hh ) * 60 );
	return String( hh ).padStart( 2, '0' ) + ':' + String( mm ).padStart( 2, '0' );

}

// ---------------------------------------------------------------- controls
// deps: { settings, fft, shore, breakers, caustics, clouds, globals, math }
// — the LIVE system objects (the same references the app itself holds, so
// a write here is a write the simulation reads). `globals` is the game's
// G (core/Globals.js); `math` is the engine's MathUtils.
export function createEnvControls( deps ) {

	const { settings, fft, shore, breakers, caustics, clouds, globals: G, math } = deps;

	// ---- plain values the controls bind to; onChange pushes them into
	// the simulation (initialised from the live systems, as AppUI does)
	const state = {
		wind: fft.local.windSpeed,
		windDir: fft.local.windDirection,
		fetch: fft.local.fetch,
		chop: fft.choppiness.value,
		swell: fft.swell.scale,
		whitecaps: 0.5,
		clarity: 1,
		surf: shore.amplitude.value,
		period: shore.period.value,
		gamma: shore.gamma.value,
		curl: shore.curl.value,
		spray: breakers ? breakers.params.spray.value : 0,
		lip: breakers ? breakers.params.sheet.value : 0,
		caustics: caustics ? caustics.strength.value : 1,
		time: settings.timeOfDay,
		azimuth: settings.sunAzimuth || 0,
		clouds: clouds ? clouds.coverage.value : 0.45,
		cirrus: clouds && clouds.cirrus ? clouds.cirrus.value : 0.5,
		storm: fft.storm ? fft.storm.value : 0, // the two bars
		seaHeight: fft.height ? fft.height.value : 1,
		preset: 'Breezy', // the OceanFFT is constructed with the game's Breezy spectrum
		advance: true, // the day/night cycle runs from load
		timeSpeed: DEFAULT_TIME_SPEED,
	};
	settings.timeSpeed = state.timeSpeed; // cycle running (see setAdvance)

	// ---- what the sea is right now: the bars' values eased, and what follows them
	const auto = { wind: true, chop: true, whitecaps: true, period: true };
	const live = { storm: state.storm, height: state.seaHeight, wind: state.wind, chop: state.chop, whitecaps: state.whitecaps, period: state.period };
	const retarget = () => {

		for ( const k in STORM_DRIVEN ) { auto[ k ] = true; state[ k ] = STORM_DRIVEN[ k ]( state.storm ); }

	};

	// ---- the game's own push functions (ui/AppUI.js semantics), fed the eased values
	const push = () => {

		// spectrum
		fft.local.windSpeed = live.wind;
		fft.local.windDirection = state.windDir;
		fft.local.fetch = state.fetch;
		fft.swell.scale = state.swell;
		fft.choppiness.value = live.chop;
		if ( fft.storm ) fft.storm.value = live.storm;
		if ( fft.height ) fft.height.value = live.height;
		fft.updateSpectrumUniforms();
		const a = math.degToRad( state.windDir );
		G.windDir.value.set( Math.cos( a ), Math.sin( a ) );
		G.windSpeed.value = live.wind;
		// whitecaps
		fft.foamBias.value = 0.5 + 0.16 * live.whitecaps + 0.01 * math.clamp( live.wind - 7, - 5, 12 );
		fft.foamDecay.value = 0.6 - 0.35 * live.whitecaps;
		// the surf: tidewater's amplitude for this storm, times the height factor
		shore.amplitude.value = state.surf = shoreAmplitude( live.storm, live.height );
		shore.period.value = live.period;
		shore.gamma.value = state.gamma;
		shore.curl.value = state.curl;
		// clarity: scale absorption/scattering around the tropical defaults; a storm stirs the water up (sea1)
		const k = 1 / Math.max( 0.2, state.clarity * ( 1 - 0.5 * live.storm ) );
		G.waterAbsorption.value.set( 0.42, 0.075, 0.035 ).multiplyScalar( 0.6 + 0.4 * k );
		G.waterScattering.value.set( 0.012, 0.018, 0.024 ).multiplyScalar( k * k );
		// a storm draws the cloud deck over (sea1: cover 0.35 -> 0.9)
		if ( clouds ) clouds.coverage.value = lerp( state.clouds, Math.max( state.clouds, 0.9 ), sstep( 0.1, 0.9, live.storm ) );

	};

	// each frame: the sea follows the bars (sea1: storm over ~5 s, height over ~0.8 s)
	const tick = ( dt ) => {

		const ease = ( k, target, tau ) => {

			const d = target - live[ k ];
			live[ k ] = Math.abs( d ) < 5e-4 ? target : live[ k ] + d * ( 1 - Math.exp( - dt / tau ) );

		};
		ease( 'storm', state.storm, SEA1.stormEase );
		ease( 'height', state.seaHeight, SEA1.heightEase );
		for ( const key in STORM_DRIVEN ) {

			if ( auto[ key ] ) live[ key ] = STORM_DRIVEN[ key ]( live.storm );
			else ease( key, state[ key ], 1.2 );

		}
		push();

	};

	const controls = {

		state,
		live, // the eased values the sea is drawn with
		systems: deps, // the live objects, for identity checks

		// read-outs for the panel: the open sea's significant wave height (sea1's Hs), the surf's offshore
		// wave height and how tall it stands when it breaks (m), for the bars' TARGET values
		info() {

			const amp = shoreAmplitude( state.storm, state.seaHeight );
			return { hs: seaHs( state.storm, state.seaHeight ), surf: amp * 2, breaker: breakerHeight( amp, state.gamma ), period: state.period, storm: state.storm };

		},

		// one slider moved: write the value; the sea follows in tick()
		setValue( key, v ) {

			switch ( key ) {

				case 'storm': state.storm = clamp( v, 0, 1 ); retarget(); break;
				case 'seaHeight': state.seaHeight = clamp( v, SEA1.heightMin, SEA1.heightMax ); break;
				case 'wind': case 'chop': case 'whitecaps': case 'period': state[ key ] = v; auto[ key ] = false; break;
				case 'windDir': case 'fetch': case 'swell': case 'clarity': case 'gamma': case 'curl': state[ key ] = v; break;
				// (tidewater's surf slider, kept for callers: the height factor that gives this amplitude)
				case 'surf': state.seaHeight = clamp( v / stormCurve( SHORE.amp, state.storm ), SEA1.heightMin, SEA1.heightMax ); break;
				case 'spray': state.spray = v; if ( breakers ) breakers.params.spray.value = v; break;
				case 'lip': state.lip = v; if ( breakers ) breakers.params.sheet.value = v; break;
				case 'caustics': state.caustics = v; if ( caustics ) caustics.strength.value = v; break;
				case 'clouds': state.clouds = v; break;
				case 'cirrus': state.cirrus = v; if ( clouds && clouds.cirrus ) clouds.cirrus.value = v; break;
				case 'time': state.time = v; settings.timeOfDay = v; break;
				case 'azimuth': state.azimuth = v; settings.sunAzimuth = v; break;
				default: return;

			}
			if ( WEATHER_KEYS.includes( key ) ) state.preset = null; // manual = custom
			tick( 0 ); // what is not eased takes effect at once

		},

		// a sea-state preset: where the two bars go, and (Calm) tidewater's own values for what follows them
		applyPreset( name ) {

			const p = SEA_PRESETS[ name ];
			if ( ! p ) return;
			state.storm = p.storm;
			state.seaHeight = p.seaHeight;
			retarget();
			for ( const k in p.manual || {} ) { state[ k ] = p.manual[ k ]; auto[ k ] = false; }
			state.preset = name;
			tick( 0 );

		},

		// the cycle play/pause (AppUI's "Advance time" toggle)
		setAdvance( on ) {

			state.advance = !! on;
			settings.timeSpeed = state.advance ? state.timeSpeed : 0;

		},

		setSpeed( v ) {

			state.timeSpeed = v;
			if ( state.advance ) settings.timeSpeed = v;

		},

		// per-frame: the game's own advance (App._frame), wrapped at 24
		advanceTime( dt ) {

			tick( Math.min( Math.max( dt, 0 ), 0.25 ) );
			if ( settings.timeSpeed !== 0 ) {

				settings.timeOfDay = ( settings.timeOfDay + dt * settings.timeSpeed + 24 ) % 24;
				state.time = settings.timeOfDay;

			}
			return settings.timeOfDay;

		},

	};

	retarget();
	tick( 0 );
	return controls;

}
