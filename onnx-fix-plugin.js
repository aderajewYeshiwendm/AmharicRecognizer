const { withMainApplication } = require('@expo/config-plugins');

module.exports = function withOnnxRuntime(config) {
  return withMainApplication(config, (config) => {
    let contents = config.modResults.contents;

    // 1. Inject the Native Import
    if (!contents.includes('import ai.onnxruntime.reactnative.OnnxruntimePackage')) {
      contents = contents.replace(
        'import com.facebook.react.PackageList',
        'import ai.onnxruntime.reactnative.OnnxruntimePackage\nimport com.facebook.react.PackageList'
      );
    }

    // 2. Inject the Package into the getPackages() list
    if (!contents.includes('add(OnnxruntimePackage())')) {
      contents = contents.replace(
        'PackageList(this).packages.apply {',
        'PackageList(this).packages.apply {\n                add(OnnxruntimePackage())'
      );
    }

    config.modResults.contents = contents;
    return config;
  });
};