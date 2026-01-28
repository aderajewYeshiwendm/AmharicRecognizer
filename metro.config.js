const { getDefaultConfig } = require('expo/metro-config');
const config = getDefaultConfig(__dirname);

// Add 'ort' to the asset extensions
config.resolver.assetExts.push('ort');

module.exports = config;