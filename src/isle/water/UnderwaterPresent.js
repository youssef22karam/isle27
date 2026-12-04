// The frame's last pass: presentation (exposure, filmic curve, gamma) — and, with the eye under water, the water
// seen from inside it. isle23's freshwater/UnderwaterView.js, cheaply.
//
// isle23 marched every pixel's line of sight through the water (14 steps, each a shadow-map lookup and a
// procedural net) for its shafts of sun, and solved the water's glow along the ray. Here the water's colour,
// its fade with distance and its glow toward the sun are already in every material (the frame's murk: three
// lines of arithmetic per pixel, engine/render/wgsl/common.js), and this pass only adds what belongs to the eye:
//
//   shafts of sun   rays fanning out from where the sun stands over the water, as curtains of light do when seen
//                   from below. Not marched: the direction from the sun's place on the screen to the pixel picks
//                   a ray out of three slowly turning sine fans, and one depth read says how much lit water lies
//                   along the pixel's sight line (a near rock stands in front of the shafts; open water is full
//                   of them). Three sines, one atan2 and one depth load.
//   the waver       what is seen wavers a little, as through moving water (the read is offset by two sines).
//   the mask        the view's rim darkens.
//   the eye         adapts as it goes down (a gain), and going under and coming up are quick, not instant.
//
// Above water this pass is the plain tonemap it replaces: one texture load, and a branch on a uniform.
import { Vector2, Vector3, Color } from '../engine/math/index.js';
import { UniformBlock } from '../engine/gpu/Uniforms.js';
import { FullscreenPass } from '../engine/render/FullscreenPass.js';
import { FrameUniforms, G } from '../engine/render/Frame.js';
const PRESENT_WGSL = /* wgsl */`
fn fragment( in: FSIn ) -> vec4f {
	let k = uwView.amount;
	var c = textureLoad( sceneColor, vec2i( in.pos.xy ), 0 ).rgb;
	if ( k > 0.002 ) {
		let dim = vec2f( textureDimensions( sceneColor ) );
		// the waver of moving water
		let wob = vec2f( sin( in.uv.y * 31.0 + frame.time * 1.3 ), cos( in.uv.x * 27.0 + frame.time * 1.1 ) ) * ( uwView.waver * k );
		let suv = clamp( in.uv + wob, vec2f( 0.0 ), vec2f( 1.0 ) );
		let spx = vec2i( clamp( suv * dim, vec2f( 0.0 ), dim - 1.0 ) );
		var seen = textureLoad( sceneColor, spx, 0 ).rgb;
		// shafts of sun standing in the water
		if ( uwView.shafts > 0.001 ) {
			let d = textureLoad( sceneDepth, spx, 0 );
			var dist = 160.0;
			if ( d > 0.0 ) { dist = min( viewDepth( d ), 160.0 ); }
			let V = viewRay( suv );
			let rel = ( suv - uwView.sunUV ) * vec2f( uwView.aspect, 1.0 );
			let ang = atan2( rel.x, rel.y );
			let t = frame.time;
			// (whole numbers of rays round the circle: no seam where the angle wraps)
			let s1 = sin( ang * 23.0 + t * 0.31 ) * 0.5 + 0.5;
			let s2 = sin( ang * 41.0 - t * 0.23 + 1.7 ) * 0.5 + 0.5;
			let s3 = sin( ang * 9.0 + t * 0.11 + 0.6 ) * 0.5 + 0.5;
			let rays = pow( s1 * s2, 1.4 ) * ( 0.4 + 0.6 * s3 ) + 0.06;
			// how much lit water lies along this sight line; nearer the sun's place the shafts are brighter;
			// looking down into the dark they are lost
			let gather = 1.0 - exp( - dist * 0.055 );
			let near = 1.0 / ( 1.0 + dot( rel, rel ) * 1.5 );
			seen += uwView.shaftColor * ( rays * gather * near * smoothstep( -0.45, 0.5, V.y ) * uwView.shafts );
		}
		c = mix( c, seen * uwView.gain, k );
	}
	c *= frame.exposure;
	c = clamp( ( c * ( 2.51 * c + 0.03 ) ) / ( c * ( 2.43 * c + 0.59 ) + 0.14 ), vec3f( 0.0 ), vec3f( 1.0 ) );
	// the mask's rim
	c *= 1.0 - k * uwView.vignette * smoothstep( 0.42, 0.92, distance( in.uv, vec2f( 0.5 ) ) );
	return vec4f( pow( c, vec3f( 1.0 / 2.2 ) ), 1.0 );
}
`;
const _dir = new Vector3();
export class UnderwaterPresent {
	constructor( { sceneRenderer } ) {
		this.params = new UniformBlock( 'UwView', {
			shaftColor: [ 'vec3f', new Color( 0, 0, 0 ) ],
			amount: [ 'f32', 0 ], // 0 above water, 1 under it
			sunUV: [ 'vec2f', new Vector2( 0.5, - 0.5 ) ], // where the sun stands over the water, on the screen
			aspect: [ 'f32', 1 ],
			shafts: [ 'f32', 0 ],
			gain: [ 'f32', 1 ], // the eye's adaptation
			waver: [ 'f32', 0.001 ],
			vignette: [ 'f32', 0.2 ],
		}, { label: 'underwater view' } );
		this.pass = new FullscreenPass( {
			label: 'present',
			colorFormats: [ navigator.gpu.getPreferredCanvasFormat() ],
			bindings: {
				uwView: { uniform: this.params },
				sceneColor: { texture: () => sceneRenderer.sceneRT.texture },
				sceneDepth: { texture: () => sceneRenderer.sceneRT.depthTexture },
			},
			code: PRESENT_WGSL,
		} );
		this.amount = 0;
		this.gain = 1;
	}
	// eye: WaterSheets.update()'s answer ( under, depth, w: how fresh the water is ). camera: the frame's.
	update( dt, eye, camera, width, height ) {
		const U = this.params.fields;
		// going under and coming up are quick, not instant: the surface washes over the eye
		this.amount += ( ( eye.under ? 1 : 0 ) - this.amount ) * ( 1 - Math.exp( - dt * 14 ) );
		if ( this.amount < 0.001 && ! eye.under ) this.amount = 0;
		U.amount.value = this.amount;
		if ( this.amount <= 0 ) { this.gain += ( 1 - this.gain ) * ( 1 - Math.exp( - dt * 1.6 ) ); return; }
		const sea = 1 - eye.w;
		// the sun's place over the water as the eye sees it from below (bent toward the zenith by the surface)
		const sun = G.sunDir.value, eta = 1 / 1.333;
		const hx = sun.x * eta, hz = sun.z * eta;
		_dir.set( hx, Math.sqrt( Math.max( 1 - hx * hx - hz * hz, 0 ) ), hz ).transformDirection( camera.matrixWorldInverse );
		const front = - _dir.z; // > 0: ahead of the eye
		const zc = Math.max( front, 0.12 ), P = camera.projectionMatrix.elements;
		U.sunUV.value.set( 0.5 + 0.5 * _dir.x * P[ 0 ] / zc, 0.5 - 0.5 * _dir.y * P[ 5 ] / zc );
		U.aspect.value = width / Math.max( height, 1 );
		// shafts: with the sun up, ahead of the eye, and fading as the eye goes down; weaker in stained fresh water
		const sunUp = Math.min( 1, Math.max( 0, ( sun.y - 0.05 ) / 0.3 ) ) * ( 1 - ( G.night.value || 0 ) );
		const ahead = Math.min( 1, Math.max( 0, ( front + 0.15 ) / 0.6 ) );
		U.shafts.value = sunUp * ahead * Math.exp( - eye.depth * 0.06 ) * ( 0.55 + 0.45 * sea );
		// they are sunlight scattered by this water: its own colour, brightened
		const murk = FrameUniforms.fields.murkColor.value;
		U.shaftColor.value.setRGB( murk.r * 1.5 + 0.02, murk.g * 1.5 + 0.03, murk.b * 1.5 + 0.02 );
		U.waver.value = 0.0004 + 0.0008 * eye.w;
		U.vignette.value = 0.16 + 0.22 * eye.w;
		// the eye opens as the light goes
		const want = eye.under ? 1 + Math.min( 0.9, eye.depth * ( 0.035 + 0.05 * eye.w ) ) : 1;
		this.gain += ( want - this.gain ) * ( 1 - Math.exp( - dt * 1.6 ) );
		U.gain.value = this.gain;
	}
	render( view ) {
		this.pass.render( { colorViews: [ view ], clear: [ 0, 0, 0, 1 ] } );
	}
}
